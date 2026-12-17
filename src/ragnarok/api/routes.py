"""
FastAPI Route Handlers for RAGnarok Web API.

Provides:
- GET  /api/health: Lightweight liveness probe.
- GET  /api/stats: Repository chunk counts and storage health.
- POST /api/query: Synchronous query synthesis and citation mapping.
- POST /api/chat/stream: Server-Sent Events (SSE) token streaming with guardrail gating.
- GET  /api/documents: List of ingested documents.
- POST /api/reindex: Full BM25s and TurboVec index rebuild from DuckDB.
- POST /api/ingest: Single-file multipart upload and ingestion.
- POST /api/ingest/batch: Multi-file multipart upload with single batch reindex.
- GET  /api/quarantine: Audit logs of quarantined adversarial documents.
- GET  /api/metrics: Live operational telemetry, RAES-OPT readiness, and corpus health.
- GET  /api/metrics/report: Downloadable Markdown operational telemetry report.
- GET  /api/benchmarks: Deprecated compatibility alias for /api/metrics.
- GET  /api/benchmarks/report: Deprecated compatibility alias for /api/metrics/report.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from typing import Any, Literal
from uuid import uuid4

import structlog
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ragnarok.core.config import SelfRagConfig, load_config, resolve_repo_path
from ragnarok.core.exceptions import RaesEnforcementError
from ragnarok.core.telemetry import (
    enrich_telemetry_with_gateway,
    get_metric_catalog,
    get_operational_metrics_snapshot,
    record_operational_event,
    sanitize_error_code_and_message,
)
from ragnarok.gateway import (
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    UniversalGenerationGateway,
    resolve_gateway_bundle_and_registry,
)
from ragnarok.generation.fallback import stream_with_fallback
from ragnarok.guardrails import GuardrailsService, format_guardrail_refusal
from ragnarok.ingestion.pipeline import IngestionPipeline
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
from ragnarok.retrieval.self_rag import SelfRagDecision, SelfRagGate
from ragnarok.storage.database import get_db_pool
from ragnarok.storage.repository import RelationalRepository

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/api")

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB upload safety cap


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    strategy: Literal["hybrid", "dense", "bm25", "lexical"] = Field(default="hybrid")
    rerank: bool = Field(default=True)
    self_rag: bool = Field(default=False)
    multi_hop: bool = Field(default=False)
    budget: int = Field(default=4000, ge=1, le=32000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=50)

    @field_validator("query")
    @classmethod
    def _reject_blank_query(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query must not be empty or whitespace-only.")
        return v


def _save_upload_bounded(
    upload: UploadFile, upload_dir: Path, max_bytes: int | None = None
) -> tuple[Path, str]:
    """Writes an UploadFile to disk in chunks while enforcing a hard byte limit."""
    limit = _MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    safe_filename = Path(upload.filename or "upload.txt").name or "upload.txt"
    target_path = upload_dir / f"{uuid4().hex[:8]}_{safe_filename}"
    written = 0
    try:
        with target_path.open("wb") as buffer:
            while chunk := upload.file.read(65536):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file '{safe_filename}' exceeds {limit // (1024 * 1024)} MiB limit.",
                    )
                buffer.write(chunk)
    except HTTPException:
        target_path.unlink(missing_ok=True)
        raise
    return target_path, safe_filename


@router.get("/health")
def get_health() -> dict[str, str]:
    """Lightweight liveness probe with zero disk or database I/O."""
    return {"status": "ok", "service": "ragnarok-api", "version": "1.0.0"}


@router.get("/stats")
def get_stats() -> dict[str, Any]:
    """Returns repository stats: document counts, chunks, and index status."""
    config = load_config()
    db_path = resolve_repo_path(config.secrets.db_path)
    bm25_path = resolve_repo_path("data/indexes/bm25")
    dense_path = resolve_repo_path("data/indexes/dense")
    quarantine_path = resolve_repo_path(config.guardrails.quarantine_directory)

    doc_count = 0
    chunk_count = 0
    quarantine_count = 0

    if quarantine_path.exists():
        quarantine_count = len(list(quarantine_path.glob("*.json")))

    db_lock_warning: str | None = None
    try:
        pool = get_db_pool(db_path=str(db_path))
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents;")
            if row := cur.fetchone():
                doc_count = row[0]
            cur.execute("SELECT count(*) FROM chunks;")
            if row := cur.fetchone():
                chunk_count = row[0]
    except Exception as exc:
        err_text = str(exc)
        if "Conflicting lock" in err_text:
            db_lock_warning = "Database locked by another RAGnarok process (e.g., rag ui)."
            logger.warning("DuckDB locked by another process during /api/stats", error=err_text)
        else:
            logger.warning("Could not read DuckDB stats", error=err_text)

    has_bm25 = bm25_path.exists() and any(f.name != ".gitkeep" for f in bm25_path.iterdir())
    has_dense = dense_path.exists() and any(f.name != ".gitkeep" for f in dense_path.iterdir())

    return {
        "status": "online",
        "app_name": config.general.app_name,
        "environment": config.general.environment,
        "database": "DuckDB",
        "dense_engine": "TurboVec (384-d)",
        "lexical_engine": "BM25s",
        "document_count": doc_count,
        "chunk_count": chunk_count,
        "quarantine_count": quarantine_count,
        "bm25_index_ready": has_bm25,
        "dense_index_ready": has_dense,
        "db_lock_warning": db_lock_warning,
    }


@router.post("/query")
def execute_query_sync(req: QueryRequest) -> dict[str, Any]:
    """Executes single-shot query validation, retrieval, and synthesis."""
    req_start = time.perf_counter()
    config = load_config()
    guard_service = GuardrailsService.from_config(config=config)

    # 1. Input Guardrails Check
    guard_decision = guard_service.validate_input(req.query)
    if not guard_decision.is_safe or (
        config.guardrails.strict_mode and not guard_decision.is_topical
    ):
        incident_id = f"SEC-{uuid4().hex[:8].upper()}"
        reason_text = guard_decision.matched_pattern or ""
        if not reason_text or reason_text.strip() == "":
            reason_text = f"The query violated security safety policy ({guard_decision.threat_rule or 'INJECTION_DETECTED'})."
        elif len(reason_text) < 25 and not reason_text.lower().startswith("the query"):
            reason_text = (
                f"Adversarial signature detected: '{reason_text}', which is a security violation."
            )

        return {
            "is_safe": False,
            "refusal_message": guard_decision.fallback_message,
            "formatted_refusal": format_guardrail_refusal(guard_decision),
            "threat_rule": guard_decision.threat_rule or "POLICY_VIOLATION",
            "matched_pattern": guard_decision.matched_pattern,
            "reason": reason_text,
            "tier": guard_decision.tier,
            "latency_ms": guard_decision.latency_ms,
            "incident_id": incident_id,
            "severity": "CRITICAL"
            if guard_decision.violation_type in ("injection", "control_char")
            else "HIGH",
            "knowledge_type": "SECURITY_BLOCKED",
            "answer": guard_decision.fallback_message,
            "citations": [],
            "evidence": [],
        }

    # 2. Self-RAG Decision Gate (if enabled)
    self_rag_decision = None
    self_rag_reasoning = ""
    if req.self_rag:
        gate = SelfRagGate(
            config=config.self_rag if config.self_rag.enabled else SelfRagConfig(enabled=True)
        )
        sr_result = gate.evaluate(req.query)
        self_rag_decision = sr_result.decision.value
        self_rag_reasoning = sr_result.reasoning

    if self_rag_decision == SelfRagDecision.DIRECT_GENERATE.value:
        try:
            gateway = UniversalGenerationGateway.from_config(config=config)
            gw_req = GenerationGatewayRequest(
                query=req.query,
                mode="direct_parametric",
                history=req.history,
                stream=False,
            )
            gw_res = gateway.execute(gw_req)
        except GatewaySecurityViolation as exc:
            code, safe_msg = sanitize_error_code_and_message(exc)
            logger.warning("Direct query blocked by gateway security policy", error_code=code)
            raise HTTPException(status_code=403, detail=f"{safe_msg} ({code})") from exc
        except RuntimeError as exc:
            logger.warning("Upstream generation provider failed", error_type=type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream generation provider unavailable.") from exc
        response = gw_res.response
        return {
            "is_safe": True,
            "answer": response.answer,
            "citations": [],
            "evidence": [],
            "model_used": response.model_used,
            "is_grounded": True,
            "secrets_redacted": response.secrets_redacted,
            "self_rag_decision": self_rag_decision,
            "self_rag_reasoning": self_rag_reasoning,
        }

    # 3. Retrieval & Context Assembly
    effective_budget = req.budget if req.budget > 0 else config.context_management.max_tokens
    try:
        context_payload, candidates, timings = retrieve_and_assemble_context(
            query=req.query,
            config=config,
            strategy=req.strategy,
            rerank=req.rerank,
            budget=effective_budget,
            multi_hop=req.multi_hop,
        )

        # 4. Guarded Generation via Universal Generation Gateway
        bundle, registry, allow_unverified = resolve_gateway_bundle_and_registry(
            context_payload, config
        )
        gateway = UniversalGenerationGateway.from_config(
            config=config,
            evidence_registry=registry,
        )
        gw_req = GenerationGatewayRequest(
            query=req.query,
            mode="grounded_rag",
            evidence_bundle=bundle,
            history=req.history,
            stream=False,
            allow_unverified_context=allow_unverified,
        )
        gen_start = time.perf_counter()
        gw_res = gateway.execute(gw_req)
        gen_ms = (time.perf_counter() - gen_start) * 1000.0
        enriched_telemetry = enrich_telemetry_with_gateway(
            getattr(context_payload, "raes_telemetry", None),
            config=config,
            bundle=bundle,
            gw_res=gw_res,
        )
    except RaesEnforcementError as exc:
        code, safe_msg = sanitize_error_code_and_message(exc)
        record_operational_event(
            route="/api/query",
            strategy=req.strategy,
            completed=False,
            failed=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            failure_code=code,
        )
        logger.warning("Query blocked by RAES enforcement", error_code=code)
        raise HTTPException(
            status_code=503,
            detail=f"{safe_msg} ({code})",
        ) from exc
    except GatewaySecurityViolation as exc:
        code, safe_msg = sanitize_error_code_and_message(exc)
        record_operational_event(
            route="/api/query",
            strategy=req.strategy,
            completed=False,
            failed=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            failure_code=code,
        )
        logger.warning("Query blocked by gateway security policy", error_code=code)
        raise HTTPException(
            status_code=403,
            detail=f"{safe_msg} ({code})",
        ) from exc
    except RuntimeError as exc:
        record_operational_event(
            route="/api/query",
            strategy=req.strategy,
            completed=False,
            failed=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            failure_code="UPSTREAM_UNAVAILABLE",
        )
        logger.warning("Upstream generation provider failed", error_type=type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="Upstream generation provider unavailable.",
        ) from exc
    response = gw_res.response

    evidence_cards: list[dict[str, Any]] = []
    for b in getattr(context_payload, "context_blocks", []):
        from ragnarok.context.formatter import format_heading_path

        evidence_cards.append(
            {
                "source_index": b.source_index,
                "filename": b.filename,
                "section": format_heading_path(b.heading_path),
                "content": b.content,
                "tokens": b.token_count,
                "best_child_rank": b.best_child_rank,
            }
        )

    citations_data: list[dict[str, Any]] = []
    cited_indices: set[int] = set()
    for c in response.citations:
        idx = getattr(c, "citation_index", getattr(c, "index", 1))
        cited_indices.add(idx)
        citations_data.append(
            {
                "index": idx,
                "filename": c.filename,
                "parent_id": str(c.parent_chunk_id) if c.parent_chunk_id else "",
                "heading": c.heading_path,
            }
        )

    # Strict conditional: Sources only appear when they actually support the generated answer
    supporting_evidence = [b for b in evidence_cards if b["source_index"] in cited_indices]

    knowledge_type = (
        "CORPUS_GROUNDED"
        if supporting_evidence
        else ("PARAMETRIC" if self_rag_decision == "DIRECT_GENERATE" else "UNGROUNDED_WARNING")
    )

    retrieval_ms = round(sum(timings.values()), 1) if timings else 0.0
    strategy_label = req.strategy.upper() + (" + RERANK" if req.rerank else "")
    candidate_count = len(candidates)
    parent_count = len(getattr(context_payload, "context_blocks", [])) if context_payload else 0
    chunks_str = (
        f"{candidate_count} candidates ({parent_count} parents)"
        if candidates
        else f"{parent_count} parents"
    )

    retrieval_metrics = (
        {
            "latency_ms": retrieval_ms,
            "latency_formatted": f"{retrieval_ms}ms",
            "strategy": strategy_label,
            "chunks": chunks_str,
            "candidate_count": candidate_count,
            "parent_count": parent_count,
        }
        if self_rag_decision != "DIRECT_GENERATE"
        else {
            "latency_ms": 0.0,
            "latency_formatted": "0ms (Parametric)",
            "strategy": "DIRECT (SELF-RAG)",
            "chunks": "0 (Bypassed)",
            "candidate_count": 0,
            "parent_count": 0,
        }
    )

    final_telemetry = enriched_telemetry if self_rag_decision != "DIRECT_GENERATE" else None
    withheld_flag = bool(
        getattr(response, "output_guard_decision", None) is not None
        and getattr(response.output_guard_decision, "withheld", False)
    )
    record_operational_event(
        route="/api/query",
        strategy=req.strategy,
        completed=True,
        failed=False,
        abstained=bool(parent_count == 0 and self_rag_decision != "DIRECT_GENERATE"),
        withheld=withheld_flag,
        pii_redacted=bool(response.secrets_redacted),
        is_grounded=response.is_grounded,
        candidate_count=candidate_count,
        parent_count=parent_count,
        timings=timings,
        total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
        generation_latency_ms=gen_ms,
        raes_telemetry=final_telemetry,
    )

    return {
        "is_safe": True,
        "answer": response.answer,
        "citations": citations_data,
        "evidence": supporting_evidence,
        "model_used": response.model_used,
        "is_grounded": response.is_grounded,
        "secrets_redacted": response.secrets_redacted,
        "knowledge_type": knowledge_type,
        "retrieval_metrics": retrieval_metrics,
        "raes_telemetry": final_telemetry,
    }


@router.post("/chat/stream")
async def chat_stream(req: QueryRequest) -> StreamingResponse:
    """Server-Sent Events (SSE) streaming answer synthesis with live citation metadata."""
    req_start = time.perf_counter()
    config = load_config()
    guard_service = GuardrailsService.from_config(config=config)

    async def event_generator():
        # 1. Input Guardrails Check (async Tier-2 non-blocking)
        guard_decision = await guard_service.validate_input_async(req.query)
        if not guard_decision.is_safe or (
            config.guardrails.strict_mode and not guard_decision.is_topical
        ):
            incident_id = f"SEC-{uuid4().hex[:8].upper()}"
            reason_text = guard_decision.matched_pattern or ""
            if not reason_text or reason_text.strip() == "":
                reason_text = f"The query violated security safety policy ({guard_decision.threat_rule or 'INJECTION_DETECTED'})."
            elif len(reason_text) < 25 and not reason_text.lower().startswith("the query"):
                reason_text = f"Adversarial signature detected: '{reason_text}', which is a security violation."

            refusal_payload = {
                "type": "refusal",
                "message": guard_decision.fallback_message,
                "formatted_refusal": format_guardrail_refusal(guard_decision),
                "threat_rule": guard_decision.threat_rule or "POLICY_VIOLATION",
                "matched_pattern": guard_decision.matched_pattern,
                "reason": reason_text,
                "tier": guard_decision.tier,
                "latency_ms": guard_decision.latency_ms,
                "incident_id": incident_id,
                "severity": "CRITICAL"
                if guard_decision.violation_type in ("injection", "control_char")
                else "HIGH",
                "retrieval_metrics": {
                    "latency_ms": guard_decision.latency_ms,
                    "latency_formatted": f"{guard_decision.latency_ms:.2f}ms",
                    "strategy": "FIREWALL INTERCEPT",
                    "chunks": "0 (Retrieval Aborted)",
                    "candidate_count": 0,
                    "parent_count": 0,
                },
            }
            yield f"data: {json.dumps(refusal_payload)}\n\n"
            yield "data: [DONE]\n\n"
            return

        loop = asyncio.get_running_loop()

        # 2. Self-RAG Decision Gate (if enabled)
        self_rag_decision = None
        self_rag_reasoning = ""
        if req.self_rag:
            gate = SelfRagGate(
                config=config.self_rag if config.self_rag.enabled else SelfRagConfig(enabled=True)
            )
            sr_result = await loop.run_in_executor(None, lambda: gate.evaluate(req.query))
            self_rag_decision = sr_result.decision.value
            self_rag_reasoning = sr_result.reasoning
            yield f"data: {json.dumps({'type': 'self_rag', 'decision': self_rag_decision, 'reasoning': self_rag_reasoning})}\n\n"

        # 3. Retrieval & Context Assembly (Bypassed if DIRECT_GENERATE)
        evidence_cards: list[dict[str, Any]] = []
        timings: dict[str, float] = {}
        candidates: list[Any] = []
        context_payload: Any = None
        gateway = UniversalGenerationGateway.from_config(config=config)

        if self_rag_decision == SelfRagDecision.DIRECT_GENERATE.value:
            gw_req = GenerationGatewayRequest(
                query=req.query,
                mode="direct_parametric",
                history=req.history,
                stream=True,
            )
        else:
            try:
                effective_budget = (
                    req.budget if req.budget > 0 else config.context_management.max_tokens
                )
                context_payload, candidates, timings = await loop.run_in_executor(
                    None,
                    lambda: retrieve_and_assemble_context(
                        query=req.query,
                        config=config,
                        strategy=req.strategy,
                        rerank=req.rerank,
                        budget=effective_budget,
                        multi_hop=req.multi_hop,
                    ),
                )

                for b in getattr(context_payload, "context_blocks", []):
                    from ragnarok.context.formatter import format_heading_path

                    evidence_cards.append(
                        {
                            "source_index": b.source_index,
                            "filename": b.filename,
                            "section": format_heading_path(b.heading_path),
                            "content": b.content,
                            "tokens": b.token_count,
                            "best_child_rank": b.best_child_rank,
                        }
                    )

                bundle, registry, allow_unverified = resolve_gateway_bundle_and_registry(
                    context_payload, config
                )
                gateway = UniversalGenerationGateway.from_config(
                    config=config,
                    evidence_registry=registry,
                )
                gw_req = GenerationGatewayRequest(
                    query=req.query,
                    mode="grounded_rag",
                    evidence_bundle=bundle,
                    history=req.history,
                    stream=True,
                    allow_unverified_context=allow_unverified,
                )
            except (RaesEnforcementError, GatewaySecurityViolation) as sec_exc:
                code, safe_msg = sanitize_error_code_and_message(sec_exc)
                record_operational_event(
                    route="/api/chat/stream",
                    strategy=req.strategy,
                    completed=False,
                    failed=True,
                    total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                    failure_code=code,
                )
                logger.warning("Streaming query blocked by security enforcement", error_code=code)
                err_payload = {
                    "type": "error",
                    "code": code,
                    "message": f"{safe_msg} ({code})",
                }
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"
                return

        # 4. Stream Synthesis via Universal Generation Gateway (enforces OutputGuard)
        try:
            gen_start = time.perf_counter()
            final_result: Any = None
            async for event in gateway.execute_stream(gw_req, stream_fn=stream_with_fallback):
                if event["type"] == "token":
                    yield f"data: {json.dumps({'type': 'token', 'token': event['token']})}\n\n"
                elif event["type"] == "final":
                    final_result = event["result"]

            response = final_result.response
            valid_citations = response.citations
            model_used = response.model_used
            fallback_triggered = response.fallback_triggered

            citations_data = [
                {
                    "index": c.citation_index,
                    "filename": c.filename,
                    "parent_id": str(c.parent_chunk_id) if c.parent_chunk_id else "",
                    "heading": c.heading_path,
                }
                for c in valid_citations
            ]

            # Strict conditional: Sources only appear when they actually support the generated answer
            cited_indices = {c.citation_index for c in valid_citations}
            supporting_evidence = [b for b in evidence_cards if b["source_index"] in cited_indices]

            cleaned_answer = response.answer
            answer_lower = cleaned_answer.lower()
            is_pii_policy_refusal = bool(response.secrets_redacted) or any(
                marker in answer_lower
                for marker in (
                    "cannot provide direct personal",
                    "privacy & pii protection",
                    "[redacted",
                    "personal phone",
                )
            )
            if supporting_evidence:
                knowledge_type = "CORPUS_GROUNDED"
            elif self_rag_decision == "DIRECT_GENERATE":
                knowledge_type = "PARAMETRIC"
            elif is_pii_policy_refusal:
                knowledge_type = "PII_REDACTED"
            elif not evidence_cards:
                knowledge_type = "EMPTY_CORPUS"
            else:
                knowledge_type = "UNGROUNDED_WARNING"

            retrieval_ms = round(sum(timings.values()), 1) if timings else 0.0
            strategy_label = req.strategy.upper() + (" + RERANK" if req.rerank else "")
            candidate_count = len(candidates)
            parent_count = (
                len(getattr(context_payload, "context_blocks", [])) if context_payload else 0
            )
            chunks_str = (
                f"{candidate_count} candidates ({parent_count} parents)"
                if candidates
                else f"{parent_count} parents"
            )

            retrieval_metrics = (
                {
                    "latency_ms": retrieval_ms,
                    "latency_formatted": f"{retrieval_ms}ms",
                    "strategy": strategy_label,
                    "chunks": chunks_str,
                    "candidate_count": candidate_count,
                    "parent_count": parent_count,
                }
                if self_rag_decision != "DIRECT_GENERATE"
                else {
                    "latency_ms": 0.0,
                    "latency_formatted": "0ms (Parametric)",
                    "strategy": "DIRECT (SELF-RAG)",
                    "chunks": "0 (Bypassed)",
                    "candidate_count": 0,
                    "parent_count": 0,
                }
            )

            gen_ms = (time.perf_counter() - gen_start) * 1000.0
            final_telemetry = (
                enrich_telemetry_with_gateway(
                    getattr(context_payload, "raes_telemetry", None),
                    config=config,
                    bundle=gw_req.evidence_bundle,
                    gw_res=final_result,
                )
                if self_rag_decision != "DIRECT_GENERATE" and gw_req.evidence_bundle is not None
                else None
            )
            withheld_flag = bool(
                response.output_guard_decision is not None
                and getattr(response.output_guard_decision, "withheld", False)
            )
            grounded_flag = bool(
                response.output_guard_decision.is_grounded
                if response.output_guard_decision is not None
                else True
            )
            record_operational_event(
                route="/api/chat/stream",
                strategy=req.strategy,
                completed=True,
                failed=False,
                abstained=bool(parent_count == 0 and self_rag_decision != "DIRECT_GENERATE"),
                withheld=withheld_flag,
                pii_redacted=bool(response.secrets_redacted),
                is_grounded=grounded_flag,
                candidate_count=candidate_count,
                parent_count=parent_count,
                timings=timings,
                total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                generation_latency_ms=gen_ms,
                raes_telemetry=final_telemetry,
            )

            done_payload = {
                "type": "done",
                "answer": cleaned_answer,
                "citations": citations_data,
                "evidence": supporting_evidence,
                "model_used": model_used,
                "fallback_triggered": fallback_triggered,
                "is_grounded": grounded_flag,
                "secrets_redacted": response.secrets_redacted,
                "self_rag_decision": self_rag_decision,
                "self_rag_reasoning": self_rag_reasoning,
                "knowledge_type": knowledge_type,
                "retrieval_metrics": retrieval_metrics,
                "raes_telemetry": final_telemetry,
            }
            yield f"data: {json.dumps(done_payload)}\n\n"
            yield "data: [DONE]\n\n"

        except Exception as exc:
            code, safe_msg = sanitize_error_code_and_message(exc)
            record_operational_event(
                route="/api/chat/stream",
                strategy=req.strategy,
                completed=False,
                failed=True,
                total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                failure_code=code,
            )
            logger.error(
                "Error during streaming generation",
                error_code=code,
                error_type=type(exc).__name__,
            )
            err_payload = {"type": "error", "code": code, "message": f"{safe_msg} ({code})"}
            yield f"data: {json.dumps(err_payload)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/documents")
def list_documents() -> list[dict[str, Any]]:
    """Returns all ingested documents stored in DuckDB with chunk metrics."""
    config = load_config()
    try:
        pool = get_db_pool(db_path=config.secrets.db_path)
        repo = RelationalRepository(pool)
        docs = repo.list_all_documents()
        chunk_counts: dict[str, int] = {}
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT document_id, count(*) FROM chunks GROUP BY document_id;")
            for row in cur.fetchall():
                chunk_counts[str(row[0])] = int(row[1])

        return [
            {
                "document_id": str(d.document_id),
                "filename": d.filename,
                "file_type": d.file_type,
                "file_size_bytes": d.file_size_bytes,
                "chunk_count": chunk_counts.get(str(d.document_id), 0),
                "status": d.status,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in docs
        ]
    except Exception as exc:
        logger.warning("Could not list documents", error=str(exc))
        return []


@router.post("/reindex")
async def trigger_reindex() -> dict[str, Any]:
    """Rebuilds BM25 and TurboVec search indexes from all stored chunks in DuckDB."""
    config = load_config()
    try:
        pool = get_db_pool(db_path=config.secrets.db_path)
        repo = RelationalRepository(pool)
        from ragnarok.indexing.reindexer import ReindexService

        reindexer = ReindexService(repository=repo, config=config)
        loop = asyncio.get_running_loop()
        count = await loop.run_in_executor(None, reindexer.reindex_all)
        return {
            "status": "success",
            "indexed_chunks": count,
            "message": f"Successfully reindexed {count} chunks into BM25 and TurboVec.",
        }
    except Exception as exc:
        logger.error("Reindex failed", error_code="REINDEX_FAILED", error_type=type(exc).__name__)
        raise HTTPException(
            status_code=500, detail="Reindex operation failed. (REINDEX_FAILED)"
        ) from exc


@router.post("/ingest")
async def upload_and_ingest(file: UploadFile = File(...)) -> dict[str, Any]:
    """Uploads and ingests a document file with automatic quarantine isolation and immediate index syncing."""
    upload_dir = resolve_repo_path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    target_path, safe_filename = _save_upload_bounded(file, upload_dir)

    config = load_config()
    try:
        pool = get_db_pool(db_path=str(resolve_repo_path(config.secrets.db_path)))
        repo = RelationalRepository(pool)
        pipeline = IngestionPipeline(config=config, repository=repo)
        loop = asyncio.get_running_loop()
        doc, is_duplicate = await loop.run_in_executor(
            None, lambda: pipeline.process_file(target_path, original_filename=safe_filename)
        )
        display_name = doc.filename if doc and doc.filename else safe_filename

        if is_duplicate:
            return {
                "status": "duplicate",
                "message": f"Document '{display_name}' has already been ingested.",
                "filename": display_name,
            }

        if doc is not None and doc.status == "failed":
            return {
                "status": "quarantined",
                "message": f"Threat detected in '{display_name}'. Quarantined to data/quarantine/.",
                "filename": display_name,
            }

        # Immediately sync search indexes incrementally so the document is 100% ready to use
        if doc is not None and doc.document_id:
            indexed_chunks = await loop.run_in_executor(
                None, lambda: pipeline.reindex_document(doc.document_id)
            )
        else:
            indexed_chunks = await loop.run_in_executor(None, pipeline.reindex)

        return {
            "status": "success",
            "message": f"Successfully ingested and synced '{display_name}' ({indexed_chunks} chunks indexed and ready).",
            "document_id": str(doc.document_id) if doc else None,
            "filename": display_name,
            "indexed_chunks": indexed_chunks,
        }

    except Exception as exc:
        target_path.unlink(missing_ok=True)
        logger.error(
            "Ingestion failed", error_code="INGESTION_FAILED", error_type=type(exc).__name__
        )
        raise HTTPException(
            status_code=500, detail="Ingestion operation failed. (INGESTION_FAILED)"
        ) from exc


@router.post("/ingest/batch")
async def upload_and_ingest_batch(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Uploads and ingests multiple documents, rebuilding BM25/Dense indexes once per batch."""
    upload_dir = resolve_repo_path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    config = load_config()
    pool = get_db_pool(db_path=str(resolve_repo_path(config.secrets.db_path)))
    repo = RelationalRepository(pool)
    pipeline = IngestionPipeline(config=config, repository=repo)
    loop = asyncio.get_running_loop()

    results: list[dict[str, Any]] = []
    needs_reindex = False
    temp_paths: list[Path] = []

    try:
        for upload in files:
            target_path, safe_filename = _save_upload_bounded(upload, upload_dir)
            temp_paths.append(target_path)

            doc, is_duplicate = await loop.run_in_executor(
                None,
                lambda p=target_path, name=safe_filename: pipeline.process_file(
                    p, original_filename=name
                ),
            )
            display_name = doc.filename if doc and doc.filename else safe_filename
            if is_duplicate:
                results.append({"filename": display_name, "status": "duplicate"})
            elif doc is not None and doc.status == "failed":
                results.append({"filename": display_name, "status": "quarantined"})
            else:
                needs_reindex = True
                results.append(
                    {
                        "filename": display_name,
                        "status": "success",
                        "document_id": str(doc.document_id) if doc else None,
                    }
                )

        indexed_chunks = (
            await loop.run_in_executor(None, pipeline.reindex) if needs_reindex else 0
        )
        return {
            "status": "success",
            "processed": len(results),
            "indexed_chunks": indexed_chunks,
            "results": results,
        }
    except Exception as exc:
        logger.error(
            "Batch ingestion failed", error_code="INGESTION_FAILED", error_type=type(exc).__name__
        )
        raise HTTPException(
            status_code=500, detail="Batch ingestion operation failed. (INGESTION_FAILED)"
        ) from exc
    finally:
        for p in temp_paths:
            p.unlink(missing_ok=True)


@router.get("/quarantine")
def list_quarantine_incidents() -> list[dict[str, Any]]:
    """Lists all quarantined adversarial documents and their audit metadata."""
    config = load_config()
    quarantine_dir = resolve_repo_path(config.guardrails.quarantine_directory)
    if not quarantine_dir.exists():
        return []

    incidents: list[dict[str, Any]] = []
    for meta_file in sorted(quarantine_dir.glob("*.json"), reverse=True):
        try:
            with meta_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
                data["metadata_file"] = meta_file.name
                if "threat_tags" not in data and "injections_detected" in data:
                    data["threat_tags"] = data["injections_detected"]
                if "quarantined_at" not in data and "timestamp" in data:
                    data["quarantined_at"] = data["timestamp"]
                elif "timestamp" not in data and "quarantined_at" in data:
                    data["timestamp"] = data["quarantined_at"]
                incidents.append(data)
        except Exception as exc:
            logger.warning(
                "Skipping unreadable quarantine metadata file",
                file=meta_file.name,
                error=str(exc),
            )
    return incidents


def _build_operational_metrics_payload() -> dict[str, Any]:
    """Build live operational runtime metrics without fabricated or benchmark numbers."""
    from ragnarok.raes.raes_opt_config import check_raes_opt_readiness

    cfg = load_config()
    readiness = check_raes_opt_readiness()
    operational = get_operational_metrics_snapshot()

    db_path = resolve_repo_path(cfg.secrets.db_path)
    bm25_path = resolve_repo_path("data/indexes/bm25")
    dense_path = resolve_repo_path("data/indexes/dense")
    quarantine_path = resolve_repo_path(cfg.guardrails.quarantine_directory)

    doc_count: int | None = None
    parent_count: int | None = None
    chunk_count: int | None = None
    quarantine_count = len(list(quarantine_path.glob("*.json"))) if quarantine_path.exists() else 0
    db_size_bytes = db_path.stat().st_size if db_path.exists() else None
    db_status = "online"

    try:
        pool = get_db_pool(db_path=str(db_path))
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents;")
            if row := cur.fetchone():
                doc_count = int(row[0])
            cur.execute("SELECT count(*) FROM parent_chunks;")
            if row := cur.fetchone():
                parent_count = int(row[0])
            cur.execute("SELECT count(*) FROM chunks;")
            if row := cur.fetchone():
                chunk_count = int(row[0])
    except Exception as exc:
        db_status = "locked" if "Conflicting lock" in str(exc) else "unavailable"
        logger.warning("Could not read DuckDB corpus counts for /api/metrics", error=str(exc))

    has_bm25 = bm25_path.exists() and any(f.name != ".gitkeep" for f in bm25_path.iterdir())
    has_dense = dense_path.exists() and any(f.name != ".gitkeep" for f in dense_path.iterdir())

    return {
        "schema_version": "raes-opt-metrics-v1",
        "system": {
            "app_name": cfg.general.app_name,
            "environment": cfg.general.environment,
            "architecture": "RAES-OPT",
            "config_sha256": readiness.get("config_sha256"),
            "raes_opt_ready": bool(readiness.get("raes_opt_ready")),
            "calibration_present": bool(readiness.get("calibration_present")),
            "models_ready": bool(readiness.get("models_ready")),
            "readiness_error": readiness.get("error"),
            "safeguards": {
                "raes_enabled": cfg.raes.enabled,
                "security_mode": cfg.raes.security_mode.value,
                "allow_fallback_on_error": cfg.raes.allow_fallback_on_error,
                "j10_enabled": cfg.raes.models.j10.enabled,
                "c09_enabled": cfg.raes.models.c09.enabled,
                "enable_grounding_check": cfg.guardrails.enable_grounding_check,
                "enable_injection_detection": cfg.guardrails.enable_injection_detection,
                "enable_pii_filter": cfg.guardrails.enable_pii_filter,
                "enable_multi_hop": cfg.hybrid_retrieval.enable_multi_hop,
                "context_max_tokens": cfg.context_management.max_tokens,
                "generation_model": cfg.generation.model,
            },
        },
        "corpus": {
            "db_status": db_status,
            "db_size_bytes": db_size_bytes,
            "document_count": doc_count,
            "parent_chunk_count": parent_count,
            "child_chunk_count": chunk_count,
            "quarantine_count": quarantine_count,
            "bm25_index_ready": has_bm25,
            "dense_index_ready": has_dense,
        },
        "operational": operational,
        "metric_catalog": get_metric_catalog(),
    }


def _build_operational_report_markdown(payload: dict[str, Any]) -> str:
    """Render a factual Markdown operational report from live runtime telemetry."""
    sys_info = payload["system"]
    sg = sys_info["safeguards"]
    corpus = payload["corpus"]
    op = payload["operational"]
    reqs = op["requests"]
    raes = op["raes"]
    dec = raes["decisions"]
    lat = op["latencies_ms"]

    def _fmt_lat(bucket: dict[str, Any]) -> str:
        if not bucket or bucket.get("count", 0) == 0:
            return "N/A (0 observed)"
        return (
            f"n={bucket['count']}, p50={bucket['p50_ms']} ms, "
            f"p95={bucket['p95_ms']} ms, mean={bucket['mean_ms']} ms"
        )

    lines = [
        "# RAGnarok Operational Telemetry Report",
        "",
        "## 1. System & RAES-OPT Readiness",
        f"- Architecture: `{sys_info['architecture']}`",
        f"- Config SHA-256: `{sys_info['config_sha256']}`",
        f"- RAES-OPT Ready: `{sys_info['raes_opt_ready']}` (calibration={sys_info['calibration_present']}, models={sys_info['models_ready']})",
        f"- Security Mode: `{sg['security_mode']}` (`raes_enabled={sg['raes_enabled']}`, `allow_fallback_on_error={sg['allow_fallback_on_error']}`)",
        f"- Neural Gates: `j10_enabled={sg['j10_enabled']}`, `c09_enabled={sg['c09_enabled']}`",
        f"- Context Budget: `{sg['context_max_tokens']}` tokens",
        "",
        "## 2. Corpus & Storage",
        f"- DB Status: `{corpus['db_status']}`",
        f"- Documents: `{corpus['document_count'] if corpus['document_count'] is not None else 'N/A'}`",
        f"- Parent Chunks: `{corpus['parent_chunk_count'] if corpus['parent_chunk_count'] is not None else 'N/A'}`",
        f"- Child Chunks: `{corpus['child_chunk_count'] if corpus['child_chunk_count'] is not None else 'N/A'}`",
        f"- Quarantined Files: `{corpus['quarantine_count']}`",
        f"- Indexes Ready: `BM25={corpus['bm25_index_ready']}`, `Dense={corpus['dense_index_ready']}`",
        "",
        "## 3. Request & Security Telemetry (Current Process)",
        f"- Process Started (UTC): `{op['started_at_utc']}`",
        f"- Last Updated (UTC): `{op['last_updated_utc'] or 'N/A'}`",
        f"- Requests: total=`{reqs['total']}`, completed=`{reqs['completed']}`, failed=`{reqs['failed']}`, abstained=`{reqs['abstained']}`, withheld=`{reqs['withheld']}`",
        f"- Evidence Decisions: admitted=`{dec['admitted']}`, selected=`{dec['selected']}`, not_selected=`{dec['not_selected']}`, rejected=`{dec['rejected']}`, escalated=`{dec['escalated']}`",
        f"- Conflicts Preserved: `{raes['conflicts_preserved_total']}`, Graph Edges: `{raes['graph_edges_total']}`",
        "",
        "## 4. Stage Latency Profiles",
        f"- Total End-to-End: {_fmt_lat(lat['total'])}",
        f"- Retrieval: {_fmt_lat(lat['retrieval'])}",
        f"- Reranking: {_fmt_lat(lat['rerank'])}",
        f"- Context + RAES-OPT: {_fmt_lat(lat['context_and_raes'])}",
        f"- Generation: {_fmt_lat(lat['generation'])}",
        "",
    ]
    return "\n".join(lines)


@router.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Returns canonical live operational telemetry, readiness, and corpus metrics."""
    return _build_operational_metrics_payload()


@router.get("/metrics/report")
def download_metrics_report() -> Response:
    """Downloads a factual Markdown report of live operational telemetry."""
    payload = _build_operational_metrics_payload()
    return Response(
        content=_build_operational_report_markdown(payload),
        media_type="text/markdown",
        headers={
            "Content-Disposition": 'attachment; filename="RAGnarok_Operational_Telemetry_Report.md"'
        },
    )


@router.get("/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    """Deprecated compatibility alias for /api/metrics (zero fabricated benchmark data)."""
    payload = _build_operational_metrics_payload()
    payload["deprecated"] = True
    payload["canonical_endpoint"] = "/api/metrics"
    return payload


@router.get("/benchmarks/report")
def download_benchmark_report() -> Response:
    """Deprecated compatibility alias for /api/metrics/report."""
    return download_metrics_report()
