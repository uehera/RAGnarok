"""P6.2 Evaluation Runner, Fail-Closed Credential Governance, Exact Pilot Selector, and Budget Controller."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import tiktoken
from pydantic import BaseModel, Field, PrivateAttr

from ragnarok.core.config import AppConfig, resolve_repo_path
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evals.generation_eval import (
    PROMPT_TEMPLATE_VERSION,
    NormalizedBenchmarkRecord,
    assert_offline_safeguards,
)
from ragnarok.evals.p6_2_corpus import SharedCorpusBuildResult
from ragnarok.evals.p6_2_generation_controls import (
    APPROVED_P6_2_MODEL,
    P62SingleModelPolicy,
    P62StreamingClientAdapter,
    default_live_litellm_chunk_stream_factory,
)
from ragnarok.evidence.registry import EvidenceRegistry
from ragnarok.gateway.contract import GenerationGatewayRequest
from ragnarok.gateway.service import (
    UniversalGenerationGateway,
    resolve_gateway_bundle_and_registry,
)
from ragnarok.generation.prompts import build_generation_messages
from ragnarok.indexing.dense import DenseIndex, EmbedderProtocol
from ragnarok.indexing.reindexer import ReindexService
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository


class BudgetExceededError(RuntimeError):
    """Raised when P6.2 token budget or stop conditions are reached."""


class CredentialAuthorizationError(RuntimeError):
    """Raised when any required credential/organization/pilot authorization is missing."""


class PilotSelectionError(RuntimeError):
    """Raised when exact 40-record pilot stratification requirements cannot be met."""


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    """Computes a defensible input token estimate using cl100k_base (with char fallback)."""
    text = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, (len(text) + 3) // 4)


class BudgetReservationRecord(BaseModel):
    """Auditable per-attempt token reservation and reconciliation record."""

    attempt_id: str
    record_id: str | None = None
    estimated_input_tokens: int
    reserved_output_tokens: int
    total_reserved_tokens: int
    actual_input_tokens: int | None = None
    actual_output_tokens: int | None = None
    actual_total_tokens: int | None = None
    accounting_source: Literal["reserved", "actual", "conservative_reservation", "conservative_anomaly"] = "reserved"
    accounting_status: Literal[
        "RESERVED",
        "RECONCILED_ACTUAL",
        "RECONCILED_ANOMALY",
        "RECONCILED_CONSERVATIVE_FAILURE",
    ] = "RESERVED"
    completion_state: Literal["PENDING", "COMPLETED", "FAILED", "INTERRUPTED"] = "PENDING"
    usage_source: str = "pending"
    anomaly_detail: str | None = None
    failure_reason: str | None = None
    created_at: str
    reconciled_at: str | None = None
    reconciliation_history: list[dict[str, Any]] = Field(default_factory=list)


class P62BudgetController(BaseModel):
    schema_version: str = "1.2.0"
    max_input_tokens_per_record: int = 6000
    max_output_tokens_per_record: int = 1000
    pilot_base_tokens: int = 115442
    pilot_contingency_tokens: int = 180000
    max_retries_per_record: int = 1
    max_consecutive_provider_errors: int = 3
    actual_cumulative_tokens: int = 0
    conservative_cumulative_tokens: int = 0
    missing_usage_attempts: int = 0
    anomalous_usage_attempts: int = 0
    consecutive_errors: int = 0
    recorded_attempt_ids: list[str] = Field(default_factory=list)
    reservations: dict[str, BudgetReservationRecord] = Field(default_factory=dict)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @property
    def active_reserved_tokens(self) -> int:
        return sum(
            r.total_reserved_tokens
            for r in self.reservations.values()
            if r.accounting_status == "RESERVED"
        )

    @property
    def committed_budget_tokens(self) -> int:
        return self.actual_cumulative_tokens + self.conservative_cumulative_tokens + self.active_reserved_tokens

    @property
    def effective_budget_tokens(self) -> int:
        return self.committed_budget_tokens

    @property
    def remaining_budget_tokens(self) -> int:
        return max(0, self.pilot_contingency_tokens - self.committed_budget_tokens)

    def _validate_reservation_inputs(
        self,
        *,
        estimated_input_tokens: int | None,
        max_output_tokens: int | None = None,
    ) -> tuple[int, int, int]:
        if estimated_input_tokens is None or estimated_input_tokens <= 0:
            raise BudgetExceededError(
                f"Reliable positive input token estimate is required (got {estimated_input_tokens!r})."
            )
        if estimated_input_tokens > self.max_input_tokens_per_record:
            raise BudgetExceededError(
                f"Estimated input tokens ({estimated_input_tokens}) exceed per-record ceiling ({self.max_input_tokens_per_record})."
            )
        out_cap = self.max_output_tokens_per_record if max_output_tokens is None else max_output_tokens
        if out_cap <= 0 or out_cap > self.max_output_tokens_per_record:
            raise BudgetExceededError(
                f"Reserved output tokens ({out_cap}) must be in [1, {self.max_output_tokens_per_record}]."
            )
        if self.consecutive_errors >= self.max_consecutive_provider_errors:
            raise BudgetExceededError(
                f"Stop condition reached: {self.consecutive_errors} consecutive provider errors."
            )
        total_reserved = estimated_input_tokens + out_cap
        if self.committed_budget_tokens + total_reserved > self.pilot_contingency_tokens:
            raise BudgetExceededError(
                f"Cumulative budget ceiling reached ({self.committed_budget_tokens} + {total_reserved} > {self.pilot_contingency_tokens})."
            )
        return estimated_input_tokens, out_cap, total_reserved

    def check_provider_quota_headroom(self, remaining_daily_quota_tokens: int | None) -> None:
        """Requires verified remaining daily provider quota >= remaining campaign ceiling before live execution."""
        if remaining_daily_quota_tokens is None:
            raise BudgetExceededError(
                "Remaining daily provider quota tokens must be explicitly verified before live execution."
            )
        remaining_ceiling = max(0, self.pilot_contingency_tokens - self.committed_budget_tokens)
        if remaining_daily_quota_tokens < remaining_ceiling:
            raise BudgetExceededError(
                f"Insufficient remaining provider quota ({remaining_daily_quota_tokens} < campaign ceiling {remaining_ceiling})."
            )

    def check_before_attempt(
        self,
        estimated_input_tokens: int | None,
        *,
        max_output_tokens: int | None = None,
    ) -> int:
        """Verifies that the full input+output reservation fits within remaining budget."""
        with self._lock:
            _, _, total_reserved = self._validate_reservation_inputs(
                estimated_input_tokens=estimated_input_tokens,
                max_output_tokens=max_output_tokens,
            )
            return total_reserved

    def reserve_before_attempt(
        self,
        *,
        attempt_id: str,
        estimated_input_tokens: int | None,
        max_output_tokens: int | None = None,
        record_id: str | None = None,
    ) -> BudgetReservationRecord:
        """Atomically validates and persists a full input+output reservation for an attempt."""
        with self._lock:
            if attempt_id in self.reservations:
                raise BudgetExceededError(f"Duplicate reservation requested for attempt_id '{attempt_id}'.")
            est_in, out_cap, total_reserved = self._validate_reservation_inputs(
                estimated_input_tokens=estimated_input_tokens,
                max_output_tokens=max_output_tokens,
            )
            now = datetime.now(UTC).isoformat()
            rec = BudgetReservationRecord(
                attempt_id=attempt_id,
                record_id=record_id,
                estimated_input_tokens=est_in,
                reserved_output_tokens=out_cap,
                total_reserved_tokens=total_reserved,
                accounting_source="reserved",
                accounting_status="RESERVED",
                completion_state="PENDING",
                usage_source="pending",
                created_at=now,
                reconciliation_history=[
                    {
                        "event": "RESERVED",
                        "timestamp": now,
                        "total_reserved_tokens": total_reserved,
                    }
                ],
            )
            self.reservations[attempt_id] = rec
            return rec

    def reconcile_attempt(
        self,
        *,
        attempt_id: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        total_tokens: int | None,
        estimated_input_tokens: int,
        usage_source: str = "provider_reported",
        failed: bool = False,
        interrupted: bool = False,
        failure_reason: str | None = None,
        record_id: str | None = None,
    ) -> BudgetReservationRecord:
        """Reconciles an attempt's reservation exactly once against actual or conservative usage."""
        with self._lock:
            res = self.reservations.get(attempt_id)
            if res is None:
                # Backward-compatible auto-reservation if called without prior reserve_before_attempt
                now = datetime.now(UTC).isoformat()
                out_cap = self.max_output_tokens_per_record
                res = BudgetReservationRecord(
                    attempt_id=attempt_id,
                    record_id=record_id,
                    estimated_input_tokens=max(1, estimated_input_tokens),
                    reserved_output_tokens=out_cap,
                    total_reserved_tokens=max(1, estimated_input_tokens) + out_cap,
                    created_at=now,
                    reconciliation_history=[
                        {
                            "event": "AUTO_RESERVED",
                            "timestamp": now,
                            "total_reserved_tokens": max(1, estimated_input_tokens) + out_cap,
                        }
                    ],
                )
                self.reservations[attempt_id] = res

            if res.accounting_status != "RESERVED" or attempt_id in self.recorded_attempt_ids:
                return res

            self.recorded_attempt_ids.append(attempt_id)
            now = datetime.now(UTC).isoformat()
            completion_state: Literal["COMPLETED", "FAILED", "INTERRUPTED"] = (
                "INTERRUPTED" if interrupted else ("FAILED" if failed else "COMPLETED")
            )

            if failed or interrupted:
                self.consecutive_errors += 1
            else:
                self.consecutive_errors = 0

            has_complete_counts = total_tokens is not None or (
                prompt_tokens is not None and completion_tokens is not None
            )
            reliable_actual = usage_source == "provider_reported" and has_complete_counts

            if reliable_actual:
                used = total_tokens if total_tokens is not None else ((prompt_tokens or 0) + (completion_tokens or 0))
                self.actual_cumulative_tokens += used
                if used > res.total_reserved_tokens:
                    self.anomalous_usage_attempts += 1
                    anomaly = (
                        f"Actual usage ({used}) exceeded reserved allowance ({res.total_reserved_tokens})."
                    )
                    acc_source: Literal["actual", "conservative_anomaly"] = "conservative_anomaly"
                    acc_status: Literal["RECONCILED_ACTUAL", "RECONCILED_ANOMALY"] = "RECONCILED_ANOMALY"
                else:
                    anomaly = None
                    acc_source = "actual"
                    acc_status = "RECONCILED_ACTUAL"

                res.actual_input_tokens = prompt_tokens
                res.actual_output_tokens = completion_tokens
                res.actual_total_tokens = used
                res.accounting_source = acc_source
                res.accounting_status = acc_status
                res.completion_state = completion_state
                res.usage_source = usage_source
                res.anomaly_detail = anomaly
                res.failure_reason = failure_reason
                res.reconciled_at = now
                res.reconciliation_history.append(
                    {
                        "event": acc_status,
                        "timestamp": now,
                        "completion_state": completion_state,
                        "actual_total_tokens": used,
                        "usage_source": usage_source,
                        "anomaly_detail": anomaly,
                    }
                )
            else:
                # Partial or unavailable usage: never treat as zero or complete; charge full reservation conservatively.
                self.missing_usage_attempts += 1
                self.conservative_cumulative_tokens += res.total_reserved_tokens
                res.actual_input_tokens = prompt_tokens if usage_source == "partial" else None
                res.actual_output_tokens = completion_tokens if usage_source == "partial" else None
                res.actual_total_tokens = None
                res.accounting_source = "conservative_reservation"
                res.accounting_status = "RECONCILED_CONSERVATIVE_FAILURE"
                res.completion_state = completion_state
                res.usage_source = usage_source
                res.failure_reason = failure_reason
                res.reconciled_at = now
                res.reconciliation_history.append(
                    {
                        "event": "RECONCILED_CONSERVATIVE_FAILURE",
                        "timestamp": now,
                        "completion_state": completion_state,
                        "charged_tokens": res.total_reserved_tokens,
                        "usage_source": usage_source,
                        "failure_reason": failure_reason,
                    }
                )
            return res

    def record_attempt_usage(
        self,
        *,
        attempt_id: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        total_tokens: int | None,
        estimated_input_tokens: int,
        failed: bool = False,
        interrupted: bool = False,
        usage_source: str | None = None,
        failure_reason: str | None = None,
    ) -> BudgetReservationRecord:
        inferred_source = usage_source
        if inferred_source is None:
            inferred_source = (
                "provider_reported"
                if (prompt_tokens is not None or completion_tokens is not None or total_tokens is not None)
                else "unavailable"
            )
        return self.reconcile_attempt(
            attempt_id=attempt_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_input_tokens=estimated_input_tokens,
            usage_source=inferred_source,
            failed=failed,
            interrupted=interrupted,
            failure_reason=failure_reason,
        )

    def save_state(self, path: Path) -> None:
        with self._lock:
            path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_state(cls, path: Path) -> P62BudgetController:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class CredentialAuthorizationRecord(BaseModel):
    slot_id: str
    credential_owner_consent: bool = False
    account_org_verified: bool = False
    provider_quota_confirmed: bool = False
    project_owner_pilot_authorized: bool = False
    authorization_evidence_ref: str | None = None

    @property
    def is_fully_authorized(self) -> bool:
        return (
            self.credential_owner_consent
            and self.account_org_verified
            and self.provider_quota_confirmed
            and self.project_owner_pilot_authorized
            and bool(self.authorization_evidence_ref)
        )


class P62CredentialGovernanceRegistry:
    """Fail-closed credential registry with zero hardcoded or assumed authorizations."""

    def __init__(self, records: dict[str, CredentialAuthorizationRecord] | None = None) -> None:
        self.records: dict[str, CredentialAuthorizationRecord] = records or {}

    def require_authorized_slot(self, slot_id: str) -> CredentialAuthorizationRecord:
        rec = self.records.get(slot_id)
        if rec is None or not rec.is_fully_authorized:
            raise CredentialAuthorizationError(
                f"Credential slot '{slot_id}' failed closed: explicit 4-factor authorization evidence is missing."
            )
        return rec


class PilotSelectionManifest(BaseModel):
    seed: int
    corpus_sha256: str
    total_selected: int
    per_stratum_counts: dict[str, int]
    selected_record_ids: list[str]
    excluded_conflict_ids: list[str] = Field(default_factory=list)


class P62PilotSelector:
    """Strictly selects exactly 40 records (20 RGB + 5/5/5/5 MultiHop) or fails closed."""

    @staticmethod
    def select(
        rgb_records: list[NormalizedBenchmarkRecord],
        multihop_records: list[NormalizedBenchmarkRecord],
        *,
        rgb_query_relevance: dict[str, dict[str, Any]] | None = None,
        corpus_sha256: str = "",
        seed: int = 20261208,
    ) -> tuple[list[NormalizedBenchmarkRecord], PilotSelectionManifest]:
        rng = np.random.default_rng(seed)
        selected: list[NormalizedBenchmarkRecord] = []
        seen_ids: set[str] = set()
        excluded_conflicts: list[str] = []

        # Validate & filter RGB
        eligible_rgb: list[NormalizedBenchmarkRecord] = []
        for r in sorted(rgb_records, key=lambda x: x.record_id):
            if r.record_id in seen_ids:
                raise PilotSelectionError(f"Duplicate RGB record_id detected: {r.record_id}")
            seen_ids.add(r.record_id)
            if not r.passages:
                raise PilotSelectionError(f"Missing source passages in RGB record: {r.record_id}")
            if rgb_query_relevance is not None:
                qr = rgb_query_relevance.get(r.original_record_id)
                if qr is None or not qr.get("pilot_eligible", True):
                    excluded_conflicts.append(r.record_id)
                    continue
            eligible_rgb.append(r)

        if len(eligible_rgb) < 20:
            raise PilotSelectionError(f"Insufficient eligible RGB records: {len(eligible_rgb)} < 20 required.")
        rgb_idx = sorted(rng.choice(len(eligible_rgb), size=20, replace=False).tolist())
        selected.extend(eligible_rgb[i] for i in rgb_idx)

        strata_counts: dict[str, int] = {"acl_2024_rgb": 20}
        mh_by_stratum: dict[str, list[NormalizedBenchmarkRecord]] = {
            "inference_query": [],
            "comparison_query": [],
            "temporal_query": [],
            "null_query": [],
        }

        for r in sorted(multihop_records, key=lambda x: x.record_id):
            if r.record_id in seen_ids:
                raise PilotSelectionError(f"Duplicate or conflicting record_id detected: {r.record_id}")
            seen_ids.add(r.record_id)
            qt = str(r.reference_metadata.get("question_type", ""))
            if qt not in mh_by_stratum:
                raise PilotSelectionError(f"Invalid or conflicting MultiHop stratum '{qt}' on {r.record_id}")
            if qt != "null_query" and not r.passages:
                raise PilotSelectionError(f"Missing source references in MultiHop record: {r.record_id}")
            mh_by_stratum[qt].append(r)

        for qt in ("inference_query", "comparison_query", "temporal_query", "null_query"):
            pool = mh_by_stratum[qt]
            if len(pool) < 5:
                raise PilotSelectionError(f"Insufficient MultiHop stratum '{qt}': {len(pool)} < 5 required.")
            chosen = sorted(rng.choice(len(pool), size=5, replace=False).tolist())
            selected.extend(pool[i] for i in chosen)
            strata_counts[qt] = 5

        manifest = PilotSelectionManifest(
            seed=seed,
            corpus_sha256=corpus_sha256,
            total_selected=len(selected),
            per_stratum_counts=strata_counts,
            selected_record_ids=[r.record_id for r in selected],
            excluded_conflict_ids=excluded_conflicts,
        )
        return selected, manifest


def default_mock_chunk_stream_factory(tokens: list[str] | None = None, usage: dict[str, int] | None = None):
    toks = tokens if tokens is not None else ["Grounded ", "mocked ", "response [1]."]

    async def _factory(model: str, messages: list[dict[str, str]], params: dict[str, Any]) -> AsyncIterator[Any]:
        for t in toks:
            yield {"id": "mock-req-1", "model": model, "choices": [{"delta": {"content": t}}]}
        if usage is not None:
            yield {"id": "mock-req-1", "model": model, "choices": [], "usage": usage}

    return _factory


def assert_p6_2_live_safeguards(cfg: AppConfig) -> None:
    """Narrowly scoped P6.2 live-execution safeguard gate (preserves P6.1 offline governance)."""
    if os.getenv("RAGNAROK_FORBID_PROD_DB") != "1":
        raise RuntimeError("RAGNAROK_FORBID_PROD_DB=1 is mandatory.")
    if not cfg.raes.enabled:
        raise RuntimeError("RAES must remain enabled (raes.enabled=True).")
    if cfg.raes.models.j10.enabled or cfg.raes.models.c09.enabled:
        raise RuntimeError("J10 and C09 must remain disabled (j10.enabled=False, c09.enabled=False).")
    if cfg.raes.models.production_activation_gate_passed:
        raise RuntimeError("production_activation_gate_passed must remain False.")
    if cfg.raes.allow_fallback_on_error:
        raise RuntimeError("allow_fallback_on_error must remain False.")
    sec = cfg.secrets.groq_api_key
    raw = sec.get_secret_value() if hasattr(sec, "get_secret_value") else (sec or "")
    if not str(raw).strip():
        raise CredentialAuthorizationError("GROQ_API_KEY is missing from local environment loader.")


class P62EvaluationRunner:
    """Executes P6.2 evaluation over a shared corpus with end-to-end streaming usage & budget tracking."""

    def __init__(
        self,
        runs_root: Path,
        *,
        policy: P62SingleModelPolicy | None = None,
        budget: P62BudgetController | None = None,
        credential_registry: P62CredentialGovernanceRegistry | None = None,
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.runs_root = runs_root
        self.policy = policy or P62SingleModelPolicy()
        self.budget = budget or P62BudgetController()
        self.credential_registry = credential_registry or P62CredentialGovernanceRegistry()
        self.embedder = embedder

    def run_over_shared_corpus(
        self,
        *,
        run_id: str,
        corpus: SharedCorpusBuildResult,
        records: list[NormalizedBenchmarkRecord],
        chunk_stream_factory: Callable[[str, list[dict[str, str]], dict[str, Any]], AsyncIterator[Any]] | None = None,
        cfg: AppConfig | None = None,
        strategy: str = "hybrid",
        rerank: bool = True,
        resume: bool = False,
        live_inference_enabled: bool = False,
        credential_slot_id: str | None = None,
        remaining_daily_quota_tokens: int | None = None,
        live_tpm_budget: int = 7500,
    ) -> dict[str, Any]:
        base_cfg = cfg or AppConfig()
        base_cfg.raes.enabled = True
        base_cfg.raes.models.j10.enabled = False
        base_cfg.raes.models.c09.enabled = False
        base_cfg.raes.models.production_activation_gate_passed = False
        base_cfg.raes.allow_fallback_on_error = False

        if live_inference_enabled:
            assert_p6_2_live_safeguards(base_cfg)
            if not credential_slot_id:
                raise CredentialAuthorizationError("credential_slot_id is required when live_inference_enabled=True.")
            self.credential_registry.require_authorized_slot(credential_slot_id)
            self.budget.check_provider_quota_headroom(remaining_daily_quota_tokens)
        else:
            assert_offline_safeguards(base_cfg, live_inference_enabled=False)

        # Ensure effective P6.2 runtime fallback is disabled regardless of global config.toml defaults.
        runtime_cfg = base_cfg.model_copy(deep=True)
        runtime_cfg.generation.fallbacks.enabled = False
        runtime_cfg.generation.fallbacks.models = []
        safe_cfg, cfg_sha = self.policy.apply_and_verify(runtime_cfg)
        stream_factory = chunk_stream_factory or (
            default_live_litellm_chunk_stream_factory()
            if live_inference_enabled
            else default_mock_chunk_stream_factory()
        )

        run_dir = self.runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        rec_path = run_dir / "records.jsonl"
        att_path = run_dir / "attempts.jsonl"
        ckpt_path = run_dir / "checkpoints.json"
        budget_path = run_dir / "budget_state.json"

        completed_ids: set[str] = set()
        if resume and ckpt_path.exists():
            completed_ids = set(json.loads(ckpt_path.read_text(encoding="utf-8"))["completed_record_ids"])
        if resume and budget_path.exists():
            self.budget = P62BudgetController.load_state(budget_path)
        safe_cfg.generation.max_tokens = min(safe_cfg.generation.max_tokens, self.budget.max_output_tokens_per_record)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "p6_2_shared.duckdb"
            bm25_dir = td_path / "indexes/bm25"
            dense_dir = td_path / "indexes/dense"
            safe_cfg.secrets.database_url = str(db_path)

            pool = DatabasePool(str(db_path))
            pool.init_schema(resolve_repo_path("scripts/init_schema.sql"))
            reg = EvidenceRegistry(pool)
            reg.ensure_schema(resolve_repo_path("scripts/migrations/002_raes_evidence_registry.sql"))
            repo = RelationalRepository(pool)

            try:
                for sdoc in corpus.documents:
                    doc = Document(
                        document_id=sdoc.document_id,
                        filename=f"{sdoc.document_id}.txt",
                        raw_file_path=f"/shared/{sdoc.document_id}",
                        parsed_file_path=f"/shared/{sdoc.document_id}.md",
                        file_type="txt",
                        file_size_bytes=len(sdoc.content.encode("utf-8")),
                        checksum=sdoc.content_sha256,
                    )
                    p = ParentChunk(document_id=doc.document_id, parent_index=0, heading_path=["Passage"], content=sdoc.content)
                    c = ChildChunk(parent_chunk_id=p.parent_chunk_id, document_id=doc.document_id, chunk_index=0, content=sdoc.content)
                    repo.insert_document(doc)
                    repo.persist_chunks_atomically(doc.document_id, [p], [c])
                    reg.register_document_evidence(
                        document=doc,
                        parent_chunks=[p],
                        child_chunks=[c],
                        provenance_status="VERIFIED",
                        publisher_identity=sdoc.source_provenance,
                        origin_uri=f"shared://{corpus.manifest.corpus_name}/{sdoc.document_id}",
                    )

                ReindexService(
                    repository=repo,
                    config=safe_cfg,
                    bm25_index_dir=bm25_dir,
                    dense_index_dir=dense_dir,
                    embedder=self.embedder,
                ).reindex_all()

                def _iso_resolve(rel_path: str | Path) -> Path:
                    s = str(rel_path)
                    if s.endswith("bm25"):
                        return bm25_dir
                    if s.endswith("dense"):
                        return dense_dir
                    return resolve_repo_path(rel_path)

                last_live_reserved = 0
                for rec in records:
                    if rec.record_id in completed_ids:
                        continue

                    t_ret_start = time.perf_counter()
                    with ExitStack() as stack:
                        stack.enter_context(patch("ragnarok.retrieval.pipeline.get_db_pool", return_value=pool))
                        stack.enter_context(patch("ragnarok.retrieval.pipeline.resolve_repo_path", side_effect=_iso_resolve))
                        if self.embedder is not None:
                            orig_load = DenseIndex.load
                            stack.enter_context(
                                patch(
                                    "ragnarok.retrieval.pipeline.DenseIndex.load",
                                    classmethod(lambda cls, path, config=None, _ol=orig_load: _ol(path, config=config, embedder=self.embedder)),
                                )
                            )
                        payload, candidates, _timings = retrieve_and_assemble_context(
                            query=rec.query,
                            config=safe_cfg,
                            strategy=strategy,
                            rerank=rerank,
                            budget=safe_cfg.context_management.max_tokens,
                        )
                    retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

                    msgs = build_generation_messages(query=rec.query, context=payload)
                    est_in = estimate_messages_tokens(msgs)
                    max_attempts = (1 + self.budget.max_retries_per_record) if live_inference_enabled else 1

                    for attempt_num in range(max_attempts):
                        if live_inference_enabled and last_live_reserved > 0:
                            # Adaptive TPM pacing to stay cleanly within provisional 8,000 TPM Free-tier limit.
                            pace_s = min(50.0, max(2.5, (last_live_reserved / max(1, live_tpm_budget)) * 60.0))
                            time.sleep(pace_s)

                        attempt_id = f"att_{uuid4().hex[:12]}"
                        reservation = self.budget.reserve_before_attempt(
                            attempt_id=attempt_id,
                            record_id=rec.record_id,
                            estimated_input_tokens=est_in,
                            max_output_tokens=safe_cfg.generation.max_tokens,
                        )
                        last_live_reserved = reservation.total_reserved_tokens
                        self.budget.save_state(budget_path)

                        streaming_adapter = P62StreamingClientAdapter(
                            stream_factory,
                            attempt_id=attempt_id,
                            approved_model=APPROVED_P6_2_MODEL,
                            estimated_input_tokens=est_in,
                        )
                        bundle, active_reg, allow_unverified = resolve_gateway_bundle_and_registry(payload, safe_cfg, evidence_registry=reg)
                        gw = UniversalGenerationGateway.from_config(config=safe_cfg, client=streaming_adapter, evidence_registry=active_reg)

                        t_gen_start = time.perf_counter()
                        try:
                            gw_res = gw.execute(GenerationGatewayRequest(query=rec.query, mode="grounded_rag", evidence_bundle=bundle, stream=False, allow_unverified_context=allow_unverified))
                            generation_ms = (time.perf_counter() - t_gen_start) * 1000.0
                            usage_rec = streaming_adapter.captured_usage
                            reconciled = self.budget.reconcile_attempt(
                                attempt_id=attempt_id,
                                record_id=rec.record_id,
                                prompt_tokens=usage_rec.prompt_tokens,
                                completion_tokens=usage_rec.completion_tokens,
                                total_tokens=usage_rec.total_tokens,
                                estimated_input_tokens=est_in,
                                usage_source=usage_rec.usage_source,
                                failed=False,
                                interrupted=False,
                            )
                            prompt_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()
                            out = {
                                "schema_version": "1.2.0",
                                "run_id": run_id,
                                "record_id": rec.record_id,
                                "attempt_id": attempt_id,
                                "attempt_number": attempt_num + 1,
                                "corpus_version": corpus.manifest.corpus_version,
                                "corpus_sha256": corpus.manifest.corpus_sha256,
                                "config_sha256": cfg_sha,
                                "prompt_version": PROMPT_TEMPLATE_VERSION,
                                "prompt_sha256": prompt_sha,
                                "prompt_messages": msgs,
                                "configured_provider": usage_rec.configured_provider,
                                "configured_model": usage_rec.configured_model,
                                "effective_model": usage_rec.effective_model,
                                "request_params": streaming_adapter.last_request_params,
                                "stream_completed": usage_rec.stream_completed,
                                "stream_interrupted": usage_rec.stream_interrupted,
                                "estimated_input_tokens": est_in,
                                "retrieval_ms": round(retrieval_ms, 2),
                                "generation_ms": round(generation_ms, 2),
                                "token_usage": {
                                    "prompt_tokens": usage_rec.prompt_tokens,
                                    "completion_tokens": usage_rec.completion_tokens,
                                    "total_tokens": usage_rec.total_tokens,
                                    "usage_source": usage_rec.usage_source,
                                },
                                "reservation": reconciled.model_dump(mode="json"),
                                "provider_request_id": usage_rec.provider_request_id,
                                "retrieval_candidates": [c.to_provenance_dict() for c in candidates],
                                "selected_evidence_ids": [str(b.parent_chunk_id) for b in payload.context_blocks],
                                "answer": gw_res.response.answer,
                                "citations": [c.model_dump(mode="json") for c in gw_res.response.citations],
                                "ghost_citations": list(gw_res.response.ghost_citations),
                                "execution_mode": "LIVE_GROQ" if live_inference_enabled else "MOCKED",
                                "error_detail": usage_rec.error_detail,
                            }
                            with rec_path.open("a", encoding="utf-8") as rf:
                                rf.write(json.dumps(out) + "\n")
                            with att_path.open("a", encoding="utf-8") as af:
                                af.write(json.dumps({
                                    "schema_version": "1.2.0",
                                    "run_id": run_id,
                                    "record_id": rec.record_id,
                                    "attempt_id": attempt_id,
                                    "attempt_number": attempt_num + 1,
                                    "status": "COMPLETED",
                                    "generation_ms": round(generation_ms, 2),
                                    "usage": out["token_usage"],
                                    "reservation": out["reservation"],
                                    "timestamp": datetime.now(UTC).isoformat(),
                                }) + "\n")
                            completed_ids.add(rec.record_id)
                            ckpt_path.write_text(json.dumps({"run_id": run_id, "completed_record_ids": sorted(completed_ids)}, indent=2) + "\n")
                            self.budget.save_state(budget_path)
                            break
                        except Exception as exc:
                            generation_ms = (time.perf_counter() - t_gen_start) * 1000.0
                            usage_rec = streaming_adapter.captured_usage
                            reconciled = self.budget.reconcile_attempt(
                                attempt_id=attempt_id,
                                record_id=rec.record_id,
                                prompt_tokens=usage_rec.prompt_tokens,
                                completion_tokens=usage_rec.completion_tokens,
                                total_tokens=usage_rec.total_tokens,
                                estimated_input_tokens=est_in,
                                usage_source=usage_rec.usage_source,
                                failed=True,
                                interrupted=usage_rec.stream_interrupted,
                                failure_reason=str(exc),
                            )
                            with att_path.open("a", encoding="utf-8") as af:
                                af.write(json.dumps({
                                    "schema_version": "1.2.0",
                                    "run_id": run_id,
                                    "record_id": rec.record_id,
                                    "attempt_id": attempt_id,
                                    "attempt_number": attempt_num + 1,
                                    "status": "FAILED",
                                    "generation_ms": round(generation_ms, 2),
                                    "stream_interrupted": usage_rec.stream_interrupted,
                                    "error": str(exc),
                                    "reservation": reconciled.model_dump(mode="json"),
                                    "timestamp": datetime.now(UTC).isoformat(),
                                }) + "\n")
                            self.budget.save_state(budget_path)
                            if streaming_adapter.policy_error is not None:
                                raise streaming_adapter.policy_error from exc
                            if attempt_num + 1 >= max_attempts:
                                raise
                            if "429" in str(exc) or "rate" in str(exc).lower():
                                time.sleep(62.0)
                            else:
                                time.sleep(5.0)
            finally:
                pool.close()

        manifest = {
            "schema_version": "1.2.0",
            "run_id": run_id,
            "corpus_version": corpus.manifest.corpus_version,
            "config_sha256": cfg_sha,
            "completed_records": len(completed_ids),
            "budget_state": self.budget.model_dump(mode="json"),
            "live_inference_enabled": live_inference_enabled,
        }
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        sums = [
            f"{hashlib.sha256((run_dir / fn).read_bytes()).hexdigest()}  {fn}"
            for fn in ["run_manifest.json", "records.jsonl", "attempts.jsonl", "checkpoints.json", "budget_state.json"]
            if (run_dir / fn).exists()
        ]
        (run_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        return manifest
