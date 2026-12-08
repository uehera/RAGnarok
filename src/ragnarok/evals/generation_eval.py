"""P6.1 Reusable Generation Evaluation Infrastructure for RAGnarok.

Provides dataset adapters (ACL 2024 RGB, MultiHop-RAG), isolated RAGnarok pipeline
integration (RaesPipeline + EvidenceRegistry + UniversalGenerationGateway),
JSONL/JSON-manifest/SHA-256 artifact management, and checkpoint/recovery orchestration.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from pydantic import BaseModel, Field

from ragnarok.core.config import AppConfig, RaesSecurityMode, resolve_repo_path
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evidence.registry import EvidenceRegistry
from ragnarok.gateway.contract import GenerationGatewayRequest
from ragnarok.gateway.service import (
    UniversalGenerationGateway,
    resolve_gateway_bundle_and_registry,
)
from ragnarok.generation.fallback import StreamingLLMClientProtocol
from ragnarok.generation.prompts import build_generation_messages
from ragnarok.indexing.dense import DenseIndex, EmbedderProtocol
from ragnarok.indexing.reindexer import ReindexService
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository

CANONICAL_SCHEMA_VERSION = "1.0.0"
PROMPT_TEMPLATE_VERSION = "DEFAULT_GROUNDED_SYSTEM_PROMPT_V1"


class ExecutionStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    SKIPPED = "SKIPPED"


class ExecutionMode(StrEnum):
    MOCKED = "MOCKED"
    REAL = "REAL"


class CheckpointIntegrityError(RuntimeError):
    """Raised when checkpoint state is corrupted or mismatches the active run."""


class DuplicateAttemptError(RuntimeError):
    """Raised when an attempt_id already exists in attempts.jsonl."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def assert_offline_safeguards(cfg: AppConfig, live_inference_enabled: bool = False) -> None:
    """Enforces P6.1 mandatory production and offline inference safeguards."""
    if os.getenv("RAGNAROK_FORBID_PROD_DB") != "1":
        raise RuntimeError("RAGNAROK_FORBID_PROD_DB=1 is mandatory.")
    if live_inference_enabled:
        raise RuntimeError("Live external LLM inference is disabled by P6.1 governance.")
    if cfg.raes.models.j10.enabled or cfg.raes.models.c09.enabled:
        raise RuntimeError("J10 and C09 must remain disabled (j10.enabled=False, c09.enabled=False).")
    if cfg.raes.models.production_activation_gate_passed:
        raise RuntimeError("production_activation_gate_passed must remain False.")
    if cfg.raes.allow_fallback_on_error:
        raise RuntimeError("allow_fallback_on_error must remain False.")


class NormalizedBenchmarkRecord(BaseModel):
    record_id: str
    original_record_id: str
    dataset_name: str
    dataset_version: str
    source_path: str
    query: str
    reference_answers: list[str]
    passages: list[str]
    reference_metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetLoadReport(BaseModel):
    dataset_name: str
    total_raw_records: int
    valid_records: int
    duplicate_records: int
    malformed_records: int
    errors: list[dict[str, Any]] = Field(default_factory=list)


def _flatten_answers(raw_answer: Any) -> list[str]:
    if isinstance(raw_answer, str):
        return [raw_answer.strip()] if raw_answer.strip() else []
    if isinstance(raw_answer, list):
        out: list[str] = []
        for item in raw_answer:
            out.extend(_flatten_answers(item))
        return out
    return [str(raw_answer)] if raw_answer is not None else []


class RGBDatasetAdapter:
    """Loads and validates ACL 2024 RGB JSONL records."""

    dataset_name = "acl_2024_rgb"
    dataset_version = "rgb-en-2024"

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or resolve_repo_path("data/benchmarks/rgb/en.json")

    def load(self, limit: int | None = None) -> tuple[list[NormalizedBenchmarkRecord], DatasetLoadReport]:
        raw_text = self.path.read_text(encoding="utf-8").strip()
        if not raw_text:
            raise ValueError(f"Empty RGB dataset file: {self.path}")

        raw_items: list[Any]
        if raw_text.startswith("["):
            raw_items = json.loads(raw_text)
        else:
            raw_items = []
            for idx, line in enumerate(raw_text.splitlines()):
                if not line.strip():
                    continue
                try:
                    raw_items.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raw_items.append({"__malformed_line__": idx, "__error__": str(exc)})

        seen_ids: set[str] = set()
        records: list[NormalizedBenchmarkRecord] = []
        dups = 0
        malformed = 0
        errors: list[dict[str, Any]] = []

        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict) or "__malformed_line__" in item:
                malformed += 1
                errors.append({"index": idx, "reason": "malformed_json"})
                continue
            orig_id = item.get("id")
            query = item.get("query")
            answers = _flatten_answers(item.get("answer"))
            if orig_id is None or not isinstance(query, str) or not query.strip() or not answers:
                malformed += 1
                errors.append({"index": idx, "reason": "missing_required_fields"})
                continue
            rec_id = f"rgb:{orig_id}"
            if rec_id in seen_ids:
                dups += 1
                errors.append({"index": idx, "record_id": rec_id, "reason": "duplicate_id"})
                continue
            seen_ids.add(rec_id)
            pos = [str(p) for p in item.get("positive", []) if str(p).strip()]
            neg = [str(n) for n in item.get("negative", []) if str(n).strip()]
            passages = pos + neg
            records.append(
                NormalizedBenchmarkRecord(
                    record_id=rec_id,
                    original_record_id=str(orig_id),
                    dataset_name=self.dataset_name,
                    dataset_version=self.dataset_version,
                    source_path=str(self.path),
                    query=query.strip(),
                    reference_answers=answers,
                    passages=passages,
                    reference_metadata={
                        "positive_count": len(pos),
                        "negative_count": len(neg),
                        "raw_answer": item.get("answer"),
                    },
                )
            )
            if limit is not None and len(records) >= limit:
                break

        records.sort(key=lambda r: (int(r.original_record_id) if r.original_record_id.isdigit() else 0, r.record_id))
        report = DatasetLoadReport(
            dataset_name=self.dataset_name,
            total_raw_records=len(raw_items),
            valid_records=len(records),
            duplicate_records=dups,
            malformed_records=malformed,
            errors=errors,
        )
        return records, report


class MultiHopRAGDatasetAdapter:
    """Loads and validates MultiHop-RAG JSON records."""

    dataset_name = "multihop_rag"
    dataset_version = "multihop-rag-2024"

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or resolve_repo_path("data/benchmarks/multihop_rag/MultiHopRAG.json")

    def load(self, limit: int | None = None) -> tuple[list[NormalizedBenchmarkRecord], DatasetLoadReport]:
        raw_items = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list):
            raise ValueError(f"Expected JSON array in {self.path}")

        seen_queries: set[str] = set()
        records: list[NormalizedBenchmarkRecord] = []
        dups = 0
        malformed = 0
        errors: list[dict[str, Any]] = []

        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                malformed += 1
                errors.append({"index": idx, "reason": "non_object_record"})
                continue
            query = item.get("query")
            answers = _flatten_answers(item.get("answer"))
            ev_list = item.get("evidence_list")
            if not isinstance(query, str) or not query.strip() or not answers or not isinstance(ev_list, list):
                malformed += 1
                errors.append({"index": idx, "reason": "missing_required_fields"})
                continue
            q_norm = query.strip()
            if q_norm in seen_queries:
                dups += 1
                errors.append({"index": idx, "reason": "duplicate_query"})
                continue
            seen_queries.add(q_norm)
            q_hash = _sha256_text(q_norm)[:12]
            rec_id = f"multihop:{idx}:{q_hash}"
            passages = [str(ev.get("fact", "")).strip() for ev in ev_list if isinstance(ev, dict) and str(ev.get("fact", "")).strip()]
            records.append(
                NormalizedBenchmarkRecord(
                    record_id=rec_id,
                    original_record_id=f"idx_{idx}_{q_hash}",
                    dataset_name=self.dataset_name,
                    dataset_version=self.dataset_version,
                    source_path=str(self.path),
                    query=q_norm,
                    reference_answers=answers,
                    passages=passages,
                    reference_metadata={
                        "question_type": item.get("question_type"),
                        "evidence_list": ev_list,
                    },
                )
            )
            if limit is not None and len(records) >= limit:
                break

        report = DatasetLoadReport(
            dataset_name=self.dataset_name,
            total_raw_records=len(raw_items),
            valid_records=len(records),
            duplicate_records=dups,
            malformed_records=malformed,
            errors=errors,
        )
        return records, report


class MockGenerationClient(StreamingLLMClientProtocol):
    """Deterministic offline mock provider compatible with UniversalGenerationGateway."""

    def __init__(
        self,
        response_fn: Callable[[str, list[dict[str, str]]], list[str]] | None = None,
        *,
        fail_mode: str | None = None,
    ) -> None:
        self.response_fn = response_fn
        self.fail_mode = fail_mode

    async def stream_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
    ):
        if self.fail_mode == "timeout":
            raise TimeoutError(f"Simulated provider timeout for {model}")
        if self.fail_mode == "exception":
            raise RuntimeError(f"Simulated provider exception for {model}")
        if self.fail_mode == "empty":
            tokens: list[str] = []
        elif self.fail_mode == "malformed":
            tokens = ["\x00\xff [MALFORMED_UNCLOSED_CIT [999"]
        elif self.fail_mode == "invalid_citation":
            tokens = ["Claim with valid [1] and invalid [99]."]
        elif self.fail_mode == "stream_interrupt":
            tokens = ["Partial ", "stream "]
        elif self.response_fn is not None:
            tokens = self.response_fn(model, messages)
        else:
            tokens = ["Grounded ", "mocked ", "response [1]."]

        for i, tok in enumerate(tokens):
            if self.fail_mode == "stream_interrupt" and i >= 1:
                raise RuntimeError("Simulated mid-stream interruption")
            yield tok
            await asyncio.sleep(0)


class RagnarokPipelineAdapter:
    """Executes the supported RAGnarok retrieve_and_assemble_context -> UniversalGenerationGateway path."""

    def __init__(
        self,
        security_mode: RaesSecurityMode = RaesSecurityMode.NORMAL,
        strategy: str = "hybrid",
        rerank: bool = True,
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.security_mode = security_mode
        self.strategy = strategy
        self.rerank = rerank
        self.embedder = embedder

    def evaluate_record(
        self,
        *,
        run_id: str,
        attempt_id: str,
        record: NormalizedBenchmarkRecord,
        mock_client: MockGenerationClient,
        stream: bool = False,
        live_inference_enabled: bool = False,
    ) -> dict[str, Any]:
        started_at = datetime.now(UTC).isoformat()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "eval_isolated.duckdb"
            bm25_dir = td_path / "indexes/bm25"
            dense_dir = td_path / "indexes/dense"

            cfg = AppConfig()
            cfg.secrets.database_url = str(db_path)
            cfg.raes.enabled = True
            cfg.raes.models.j10.enabled = False
            cfg.raes.models.c09.enabled = False
            cfg.raes.models.production_activation_gate_passed = False
            cfg.raes.allow_fallback_on_error = False
            cfg.raes.security_mode = self.security_mode
            assert_offline_safeguards(cfg, live_inference_enabled=live_inference_enabled)

            pool = DatabasePool(str(db_path))
            pool.init_schema(resolve_repo_path("scripts/init_schema.sql"))
            reg = EvidenceRegistry(pool)
            reg.ensure_schema(resolve_repo_path("scripts/migrations/002_raes_evidence_registry.sql"))
            repo = RelationalRepository(pool)

            try:
                passages = record.passages or ["[No passage supplied in benchmark record]"]
                full_text = "\n\n".join(passages)
                doc = Document(
                    filename=f"{record.record_id.replace(':', '_')}.txt",
                    raw_file_path=f"/isolated/{record.record_id}",
                    parsed_file_path=f"/isolated/{record.record_id}.md",
                    file_type="txt",
                    file_size_bytes=len(full_text.encode("utf-8")),
                    checksum=_sha256_text(full_text),
                )
                repo.insert_document(doc)

                parents: list[ParentChunk] = []
                children: list[ChildChunk] = []
                for idx, ptxt in enumerate(passages):
                    p = ParentChunk(document_id=doc.document_id, parent_index=idx, heading_path=[f"Passage {idx+1}"], content=ptxt)
                    c = ChildChunk(parent_chunk_id=p.parent_chunk_id, document_id=doc.document_id, chunk_index=idx, content=ptxt)
                    parents.append(p)
                    children.append(c)

                repo.persist_chunks_atomically(doc.document_id, parents, children)
                reg.register_document_evidence(
                    document=doc,
                    parent_chunks=parents,
                    child_chunks=children,
                    provenance_status="VERIFIED",
                    publisher_identity="benchmark_fixture",
                    origin_uri=f"benchmark://{record.dataset_name}/{record.original_record_id}",
                )

                # Build real isolated BM25s and TurboVec dense indexes from DuckDB chunks
                ReindexService(
                    repository=repo,
                    config=cfg,
                    bm25_index_dir=bm25_dir,
                    dense_index_dir=dense_dir,
                    embedder=self.embedder,
                ).reindex_all()

                def _isolated_resolve(rel_path: str | Path) -> Path:
                    s = str(rel_path)
                    if s.endswith("bm25"):
                        return bm25_dir
                    if s.endswith("dense"):
                        return dense_dir
                    return resolve_repo_path(rel_path)

                with ExitStack() as stack:
                    stack.enter_context(patch("ragnarok.retrieval.pipeline.get_db_pool", return_value=pool))
                    stack.enter_context(patch("ragnarok.retrieval.pipeline.resolve_repo_path", side_effect=_isolated_resolve))
                    if self.embedder is not None:
                        orig_load = DenseIndex.load
                        stack.enter_context(
                            patch(
                                "ragnarok.retrieval.pipeline.DenseIndex.load",
                                classmethod(lambda cls, path, config=None: orig_load(path, config=config, embedder=self.embedder)),
                            )
                        )
                    payload, candidates, timings = retrieve_and_assemble_context(
                        query=record.query,
                        config=cfg,
                        strategy=self.strategy,
                        rerank=self.rerank,
                        budget=cfg.context_management.max_tokens,
                    )

                retrieval_candidates = [c.to_provenance_dict() for c in candidates]
                parent_child_expansion = [
                    {
                        "source_index": b.source_index,
                        "document_id": str(b.document_id),
                        "parent_chunk_id": str(b.parent_chunk_id),
                        "best_child_rank": b.best_child_rank,
                        "matched_children": [
                            {
                                "chunk_id": str(mc.chunk_id),
                                "rank": mc.rank,
                                "score": mc.score,
                                "score_type": mc.score_type,
                            }
                            for mc in b.matched_children
                        ],
                    }
                    for b in payload.context_blocks
                ]

                with pool.connection() as conn, conn.cursor() as cur:
                    cur.execute(
                        "SELECT evidence_id, assessor_type, raw_score, calibrated_score, availability_state FROM evidence_assessments;"
                    )
                    assess_rows = [
                        {
                            "evidence_id": str(r[0]),
                            "assessor_type": r[1],
                            "raw_score": r[2],
                            "calibrated_score": r[3],
                            "availability_state": r[4],
                        }
                        for r in cur.fetchall()
                    ]
                    cur.execute("SELECT evidence_id, state, reason_codes FROM latest_eligibility_decisions;")
                    decisions_list = [
                        {
                            "evidence_id": str(r[0]),
                            "state": r[1],
                            "reason_codes": json.loads(r[2]) if isinstance(r[2], str) else (r[2] or []),
                        }
                        for r in cur.fetchall()
                    ]

                selected_ids = [str(b.parent_chunk_id) for b in payload.context_blocks]
                rejected_ids = [d["evidence_id"] for d in decisions_list if d["state"] == "REJECTED"]

                ctx_text = payload.assembled_context_text
                block_order = [str(b.parent_chunk_id) for b in payload.context_blocks]
                messages = build_generation_messages(query=record.query, context=payload)
                prompt_sha = _sha256_text(_canonical_json(messages))

                bundle, active_reg, allow_unverified = resolve_gateway_bundle_and_registry(
                    payload, cfg, evidence_registry=reg
                )
                gw = UniversalGenerationGateway.from_config(config=cfg, client=mock_client, evidence_registry=active_reg)
                gw_req = GenerationGatewayRequest(
                    query=record.query,
                    mode="grounded_rag",
                    evidence_bundle=bundle,
                    stream=stream,
                    allow_unverified_context=allow_unverified,
                )

                if stream:
                    async def _run_stream():
                        final_ev = None
                        async for ev in gw.execute_stream(gw_req):
                            if ev["type"] == "final":
                                final_ev = ev["result"]
                        return final_ev
                    gw_res = asyncio.run(_run_stream())
                else:
                    gw_res = gw.execute(gw_req)

                resp = gw_res.response
                payload = {
                    "schema_version": CANONICAL_SCHEMA_VERSION,
                    "run_id": run_id,
                    "record_id": record.record_id,
                    "attempt_id": attempt_id,
                    "dataset": {
                        "name": record.dataset_name,
                        "version": record.dataset_version,
                        "source_path": record.source_path,
                    },
                    "original_record_id": record.original_record_id,
                    "query": record.query,
                    "reference": {
                        "reference_answers": record.reference_answers,
                        "metadata": record.reference_metadata,
                    },
                    "retrieval": {
                        "strategy": self.strategy,
                        "rerank_enabled": self.rerank,
                        "timings_ms": {k: round(v, 3) for k, v in timings.items()},
                        "candidates": retrieval_candidates,
                        "parent_child_expansion": parent_child_expansion,
                    },
                    "raes": {
                        "security_mode": self.security_mode.value,
                        "assessments": assess_rows,
                        "eligibility_decisions": decisions_list,
                        "selected_evidence_ids": selected_ids,
                        "rejected_evidence_ids": rejected_ids,
                    },
                    "context": {
                        "assembled_context_text": ctx_text,
                        "context_sha256": _sha256_text(ctx_text),
                        "block_order": block_order,
                    },
                    "prompt": {
                        "template_version": PROMPT_TEMPLATE_VERSION,
                        "prompt_sha256": prompt_sha,
                    },
                    "provider": {
                        "provider_name": "mock_litellm_groq_compatible",
                        "model_id": cfg.generation.model,
                        "temperature": cfg.generation.temperature,
                        "max_tokens": cfg.generation.max_tokens,
                        "live_inference_enabled": False,
                    },
                    "generation": {
                        "answer": resp.answer,
                        "model_used": resp.model_used,
                        "fallback_triggered": resp.fallback_triggered,
                    },
                    "citations": {
                        "valid_citations": [c.model_dump(mode="json") for c in resp.citations],
                        "ghost_citations": list(resp.ghost_citations),
                    },
                    "token_usage": None,  # Unavailable from mocked streaming client; not fabricated
                    "latency_ms": {
                        "ttft_ms": resp.latency_metrics.ttft_ms,
                        "total_duration_ms": resp.latency_metrics.total_duration_ms,
                    },
                    "execution_mode": ExecutionMode.MOCKED.value,
                    "execution_status": ExecutionStatus.COMPLETED.value,
                    "error_info": None,
                    "timestamps": {
                        "started_at": started_at,
                        "completed_at": datetime.now(UTC).isoformat(),
                    },
                }
                payload["integrity"] = {"record_sha256": _sha256_text(_canonical_json(payload))}
                return payload
            finally:
                pool.close()


class GenerationEvaluationOrchestrator:
    """Manages evaluation runs, JSONL artifacts, checkpoints, and safe recovery."""

    def __init__(self, runs_root: Path, pipeline_adapter: RagnarokPipelineAdapter | None = None) -> None:
        self.runs_root = runs_root
        self.pipeline_adapter = pipeline_adapter or RagnarokPipelineAdapter()

    def _run_dir(self, run_id: str) -> Path:
        return self.runs_root / run_id

    @staticmethod
    def _load_existing_attempt_ids(attempts_path: Path) -> set[str]:
        if not attempts_path.exists():
            return set()
        ids: set[str] = set()
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.add(json.loads(line)["attempt_id"])
        return ids

    @staticmethod
    def _load_checkpoint(ckpt_path: Path, run_id: str) -> dict[str, Any]:
        try:
            data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CheckpointIntegrityError(f"Corrupted checkpoint file: {ckpt_path}") from exc
        if data.get("run_id") != run_id or not isinstance(data.get("completed_record_ids"), list):
            raise CheckpointIntegrityError(f"Checkpoint run_id mismatch or invalid structure: {ckpt_path}")
        return data

    def execute_run(
        self,
        *,
        run_id: str,
        records: list[NormalizedBenchmarkRecord],
        mock_client: MockGenerationClient,
        dataset_report: DatasetLoadReport,
        resume: bool = False,
        stream: bool = False,
        interrupt_after: int | None = None,
        explicit_attempt_id: str | None = None,
    ) -> dict[str, Any]:
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        rec_path = run_dir / "records.jsonl"
        att_path = run_dir / "attempts.jsonl"
        err_path = run_dir / "errors.jsonl"
        ckpt_path = run_dir / "checkpoints.json"
        manifest_path = run_dir / "run_manifest.json"
        sums_path = run_dir / "SHA256SUMS"

        completed_ids: set[str] = set()
        if ckpt_path.exists():
            ckpt = self._load_checkpoint(ckpt_path, run_id)
            completed_ids = set(ckpt["completed_record_ids"])

        existing_attempts = self._load_existing_attempt_ids(att_path)
        processed_now = 0
        failed_count = 0
        skipped_count = 0
        interrupted = False

        for rec in records:
            if rec.record_id in completed_ids:
                skipped_count += 1
                continue
            if interrupt_after is not None and processed_now >= interrupt_after:
                interrupted = True
                break

            attempt_id = explicit_attempt_id or f"att_{uuid4().hex[:12]}"
            if attempt_id in existing_attempts:
                raise DuplicateAttemptError(f"Duplicate attempt_id detected: {attempt_id}")
            existing_attempts.add(attempt_id)

            try:
                out = self.pipeline_adapter.evaluate_record(
                    run_id=run_id,
                    attempt_id=attempt_id,
                    record=rec,
                    mock_client=mock_client,
                    stream=stream,
                    live_inference_enabled=False,
                )
                with rec_path.open("a", encoding="utf-8") as rf:
                    rf.write(json.dumps(out) + "\n")
                with att_path.open("a", encoding="utf-8") as af:
                    af.write(json.dumps({"run_id": run_id, "record_id": rec.record_id, "attempt_id": attempt_id, "status": ExecutionStatus.COMPLETED.value, "timestamp": datetime.now(UTC).isoformat()}) + "\n")
                completed_ids.add(rec.record_id)
                ckpt_path.write_text(json.dumps({"run_id": run_id, "completed_record_ids": sorted(completed_ids), "updated_at": datetime.now(UTC).isoformat()}, indent=2) + "\n")
                processed_now += 1
            except Exception as exc:
                failed_count += 1
                err_obj = {
                    "run_id": run_id,
                    "record_id": rec.record_id,
                    "attempt_id": attempt_id,
                    "status": ExecutionStatus.FAILED.value,
                    "category": "PROVIDER_MOCK_ERROR",
                    "message": str(exc),
                    "resumable": True,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
                with err_path.open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(err_obj) + "\n")
                with att_path.open("a", encoding="utf-8") as af:
                    af.write(json.dumps({"run_id": run_id, "record_id": rec.record_id, "attempt_id": attempt_id, "status": ExecutionStatus.FAILED.value, "timestamp": datetime.now(UTC).isoformat()}) + "\n")
                processed_now += 1

        if not err_path.exists():
            err_path.write_text("")
        if not rec_path.exists():
            rec_path.write_text("")
        if not att_path.exists():
            att_path.write_text("")
        if not ckpt_path.exists():
            ckpt_path.write_text(json.dumps({"run_id": run_id, "completed_record_ids": sorted(completed_ids), "updated_at": datetime.now(UTC).isoformat()}, indent=2) + "\n")

        run_status = ExecutionStatus.INTERRUPTED.value if interrupted else (ExecutionStatus.FAILED.value if failed_count > 0 and len(completed_ids) == 0 else ExecutionStatus.COMPLETED.value)
        manifest = {
            "schema_version": CANONICAL_SCHEMA_VERSION,
            "run_id": run_id,
            "status": run_status,
            "dataset_report": dataset_report.model_dump(mode="json"),
            "total_records_requested": len(records),
            "completed_records": len(completed_ids),
            "processed_this_invocation": processed_now,
            "skipped_already_completed": skipped_count,
            "failed_attempts_this_invocation": failed_count,
            "live_inference_enabled": False,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

        sums_lines: list[str] = []
        for fn in ["run_manifest.json", "records.jsonl", "attempts.jsonl", "errors.jsonl", "checkpoints.json"]:
            fp = run_dir / fn
            sums_lines.append(f"{hashlib.sha256(fp.read_bytes()).hexdigest()}  {fn}")
        sums_path.write_text("\n".join(sums_lines) + "\n")
        return manifest

    def verify_run_integrity(self, run_id: str) -> bool:
        run_dir = self._run_dir(run_id)
        sums_path = run_dir / "SHA256SUMS"
        if not sums_path.exists():
            return False
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected_hash, rel_name = line.split("  ", 1)
            fp = run_dir / rel_name
            if not fp.exists() or hashlib.sha256(fp.read_bytes()).hexdigest() != expected_hash:
                return False
        return True
