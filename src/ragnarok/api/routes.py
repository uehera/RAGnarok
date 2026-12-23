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
import os
import time
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import structlog
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ragnarok.core.config import SelfRagConfig, load_config, resolve_repo_path
from ragnarok.core.exceptions import RaesEnforcementError
from ragnarok.core.telemetry import (
    begin_operational_request,
    build_sanitized_error_payload,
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
from ragnarok.storage.database import get_db_pool, inspect_corpus_and_index_health
from ragnarok.storage.repository import RelationalRepository

logger = structlog.get_logger(__name__)
_GUARDRAILS_CACHE: dict[str, GuardrailsService] = {}


def _get_shared_guardrails(config: Any) -> GuardrailsService:
    """Reuse GuardrailsService per serialized guardrails config within the process."""
    key = config.guardrails.model_dump_json()
    svc = _GUARDRAILS_CACHE.get(key)
    if svc is None:
        svc = GuardrailsService.from_config(config=config)
        _GUARDRAILS_CACHE[key] = svc
    return svc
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


@router.get("/warmup")
def get_warmup() -> dict[str, Any]:
    """Return non-blocking background model warmup status."""
    from ragnarok.retrieval.pipeline import get_warmup_status

    cfg = load_config()
    status = dict(get_warmup_status())
    status["raes_enabled"] = bool(cfg.raes.enabled)
    status["indexing_backend"] = cfg.indexing.backend
    status["active_model"] = cfg.generation.model
    status["provider_configured"] = bool(
        cfg.secrets.gemini_api_key
        or cfg.secrets.groq_api_key
        or cfg.secrets.openai_api_key
        or cfg.secrets.anthropic_api_key
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OLLAMA_BASE_URL")
        or cfg.generation.model.startswith(("ollama/", "ollama_chat/", "vllm/", "lm_studio/"))
    )
    return status


@router.get("/ready")
def get_ready() -> Response:
    """Readiness probe checking DuckDB, retrieval indexes, and RAES-OPT model availability."""
    from ragnarok.raes.raes_opt_config import check_raes_opt_readiness

    config = load_config()
    health = inspect_corpus_and_index_health(
        db_path=resolve_repo_path(config.secrets.db_path),
        bm25_path=resolve_repo_path("data/indexes/bm25"),
        dense_path=resolve_repo_path("data/indexes/dense"),
        quarantine_path=resolve_repo_path(config.guardrails.quarantine_directory),
    )
    readiness = check_raes_opt_readiness()
    db_ok = health.get("db_status") == "ok"
    raes_ok = bool(readiness.get("raes_opt_ready")) if config.raes.enabled else True
    ready = bool(db_ok and raes_ok)
    body = {
        "status": "ready" if ready else "degraded",
        "ready": ready,
        "db_status": health.get("db_status"),
        "corpus_ready": health.get("corpus_ready"),
        "bm25_index_ready": health.get("bm25_index_ready"),
        "dense_index_ready": health.get("dense_index_ready"),
        "raes_opt_ready": bool(readiness.get("raes_opt_ready")),
        "raes_error": readiness.get("error"),
        "provider_configured": bool(
            config.secrets.gemini_api_key
            or config.secrets.groq_api_key
            or config.secrets.openai_api_key
            or config.secrets.anthropic_api_key
            or os.environ.get("OPENROUTER_API_KEY")
            or config.generation.model.startswith(("ollama/", "ollama_chat/", "vllm/", "lm_studio/"))
        ),
        "generation_model": config.generation.model,
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)


@router.get("/stats")
def get_stats() -> dict[str, Any]:
    """Returns repository stats: document counts, chunks, and index status."""
    config = load_config()
    health = inspect_corpus_and_index_health(
        db_path=resolve_repo_path(config.secrets.db_path),
        bm25_path=resolve_repo_path("data/indexes/bm25"),
        dense_path=resolve_repo_path("data/indexes/dense"),
        quarantine_path=resolve_repo_path(config.guardrails.quarantine_directory),
    )

    use_tantivy_usearch = (
        config.indexing.backend == "tantivy_usearch" and not config.raes.enabled
    )

    return {
        "status": "online",
        "app_name": config.general.app_name,
        "environment": config.general.environment,
        "database": "DuckDB",
        "db_status": health["db_status"],
        "db_error": health["db_error"],
        "dense_engine": (
            f"USearch {config.indexing.usearch_dtype.upper()} ({config.dense_retrieval.vector_dimension}-d)"
            if use_tantivy_usearch
            else f"TurboVec ({config.dense_retrieval.vector_dimension}-d)"
        ),
        "lexical_engine": "Tantivy" if use_tantivy_usearch else "BM25s",
        "document_count": health["document_count"],
        "parent_chunk_count": health["parent_chunk_count"],
        "chunk_count": health["child_chunk_count"],
        "quarantine_count": health["quarantine_count"],
        "bm25_index_ready": health["bm25_index_ready"],
        "bm25_index_detail": health["bm25_index_detail"],
        "dense_index_ready": health["dense_index_ready"],
        "dense_index_detail": health["dense_index_detail"],
        "corpus_ready": health["corpus_ready"],
        "db_lock_warning": health["db_lock_warning"],
    }


def _is_model_abstention(answer: str, *, empty_context: bool) -> bool:
    """Detect authoritative model-generated abstention when context was non-empty."""
    if empty_context:
        return False
    lowered = (answer or "").lower()
    return any(
        marker in lowered
        for marker in (
            "insufficient evidence",
            "cannot determine from the provided",
            "not mentioned in the provided",
            "no relevant information in the provided",
            "i cannot answer based on the provided",
        )
    )


@router.post("/query")
def execute_query_sync(req: QueryRequest) -> dict[str, Any]:
    """Executes single-shot query validation, retrieval, and synthesis."""
    req_start = time.perf_counter()
    begin_operational_request()
    config = load_config()
    guard_service = _get_shared_guardrails(config)

    # 1. Input Guardrails Check
    guard_decision = guard_service.validate_input(req.query, history=req.history)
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

        record_operational_event(
            route="/api/query",
            strategy=req.strategy,
            terminal_outcome="input_guard_rejected",
            completed=False,
            failed=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            failure_code=guard_decision.threat_rule or "POLICY_VIOLATION",
            from_in_progress=True,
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
            gen_start = time.perf_counter()
            gw_res = gateway.execute(gw_req)
            gen_ms = (time.perf_counter() - gen_start) * 1000.0
        except GatewaySecurityViolation as exc:
            code, safe_msg = sanitize_error_code_and_message(exc)
            record_operational_event(
                route="/api/query",
                strategy="direct",
                terminal_outcome="gateway_rejected",
                completed=False,
                failed=True,
                total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                failure_code=code,
                from_in_progress=True,
            )
            logger.warning("Direct query blocked by gateway security policy", error_code=code)
            raise HTTPException(status_code=403, detail=f"{safe_msg} ({code})") from exc
        except RuntimeError as exc:
            record_operational_event(
                route="/api/query",
                strategy="direct",
                terminal_outcome="provider_failed",
                completed=False,
                failed=True,
                total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                failure_code="UPSTREAM_UNAVAILABLE",
                from_in_progress=True,
            )
            logger.warning("Upstream generation provider failed", error_type=type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream generation provider unavailable.") from exc
        response = gw_res.response
        record_operational_event(
            route="/api/query",
            strategy="direct",
            terminal_outcome="completed",
            completed=True,
            failed=False,
            empty_context_abstained=False,
            model_abstained=_is_model_abstention(response.answer, empty_context=False),
            pii_redacted=bool(response.secrets_redacted),
            is_grounded=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            generation_latency_ms=gen_ms,
            from_in_progress=True,
        )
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

    from ragnarok.core.conversational import match_instant_reply

    instant = match_instant_reply(req.query)
    if instant is not None:
        record_operational_event(
            route="/api/query",
            strategy="instant",
            terminal_outcome="completed",
            completed=True,
            failed=False,
            is_grounded=False,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            generation_latency_ms=0.0,
            from_in_progress=True,
        )
        return {
            "is_safe": True,
            "answer": instant.reply,
            "citations": [],
            "evidence": [],
            "model_used": "instant-predefined",
            "is_grounded": False,
            "secrets_redacted": [],
            "knowledge_type": "CONVERSATIONAL",
            "instant_intent": instant.intent,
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

        if not getattr(context_payload, "context_blocks", None):
            from ragnarok.core.conversational import match_empty_corpus_overview

            overview = match_empty_corpus_overview(req.query)
            if overview is not None:
                record_operational_event(
                    route="/api/query",
                    strategy=req.strategy,
                    terminal_outcome="completed",
                    completed=True,
                    failed=False,
                    empty_context_abstained=False,
                    model_abstained=False,
                    is_grounded=False,
                    candidate_count=len(candidates),
                    parent_count=0,
                    timings=timings,
                    total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                    generation_latency_ms=0.0,
                    from_in_progress=True,
                )
                return {
                    "is_safe": True,
                    "answer": overview,
                    "citations": [],
                    "evidence": [],
                    "model_used": "built-in-overview",
                    "is_grounded": False,
                    "secrets_redacted": [],
                    "knowledge_type": "SYSTEM_OVERVIEW",
                }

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
            terminal_outcome="raes_rejected",
            completed=False,
            failed=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            failure_code=code,
            from_in_progress=True,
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
            terminal_outcome="gateway_rejected",
            completed=False,
            failed=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            failure_code=code,
            from_in_progress=True,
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
            terminal_outcome="provider_failed",
            completed=False,
            failed=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            failure_code="UPSTREAM_UNAVAILABLE",
            from_in_progress=True,
        )
        logger.warning("Upstream generation provider failed", error_type=type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="Upstream generation provider unavailable.",
        ) from exc
    except Exception as exc:
        code, safe_msg = sanitize_error_code_and_message(exc)
        record_operational_event(
            route="/api/query",
            strategy=req.strategy,
            terminal_outcome="internal_failed",
            completed=False,
            failed=True,
            total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
            failure_code=code,
            from_in_progress=True,
        )
        raise HTTPException(status_code=500, detail=f"{safe_msg} ({code})") from exc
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
    empty_ctx_flag = bool(parent_count == 0 and self_rag_decision != "DIRECT_GENERATE")
    record_operational_event(
        route="/api/query",
        strategy=req.strategy,
        terminal_outcome="completed",
        completed=True,
        failed=False,
        empty_context_abstained=empty_ctx_flag,
        model_abstained=_is_model_abstention(response.answer, empty_context=empty_ctx_flag),
        withheld=withheld_flag,
        pii_redacted=bool(response.secrets_redacted),
        is_grounded=response.is_grounded,
        candidate_count=candidate_count,
        parent_count=parent_count,
        timings=timings,
        total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
        generation_latency_ms=gen_ms,
        raes_telemetry=final_telemetry,
        from_in_progress=True,
    )

    from ragnarok.generation.citations import compute_citation_coverage
    from ragnarok.guardrails.output_guard import (
        build_provenance_receipt,
        verify_numeric_citation_integrity,
    )

    citation_coverage = (
        compute_citation_coverage(response.answer) if supporting_evidence else None
    )

    unverified_numbers = (
        verify_numeric_citation_integrity(
            response.answer, [str(e.get("content", "")) for e in supporting_evidence]
        )
        if supporting_evidence
        else []
    )
    provenance_receipt = (
        build_provenance_receipt(
            query=req.query,
            evidence_cards=supporting_evidence,
            citations=citations_data,
            model_used=response.model_used,
        )
        if supporting_evidence
        else None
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
        "unverified_numbers": unverified_numbers,
        "provenance_receipt": provenance_receipt,
        "citation_coverage": citation_coverage,
    }


@router.post("/chat/stream")
async def chat_stream(req: QueryRequest) -> StreamingResponse:
    """Server-Sent Events (SSE) streaming answer synthesis with live citation metadata."""
    req_start = time.perf_counter()
    begin_operational_request()
    config = load_config()
    guard_service = _get_shared_guardrails(config)

    async def event_generator():
        terminal_recorded = False
        try:
            # 1. Input Guardrails Check (async Tier-2 non-blocking)
            guard_decision = await guard_service.validate_input_async(req.query, history=req.history)
            if not guard_decision.is_safe or (
                config.guardrails.strict_mode and not guard_decision.is_topical
            ):
                record_operational_event(
                    route="/api/chat/stream",
                    strategy=req.strategy,
                    terminal_outcome="input_guard_rejected",
                    completed=False,
                    failed=True,
                    total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                    failure_code=guard_decision.threat_rule or "POLICY_VIOLATION",
                    from_in_progress=True,
                )
                terminal_recorded = True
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

            from ragnarok.core.conversational import (
                match_empty_corpus_overview,
                match_instant_reply,
            )
            from ragnarok.guardrails.input_guard import is_trivial_greeting

            instant = match_instant_reply(req.query)
            if instant is not None:
                yield f"data: {json.dumps({'type': 'token', 'token': instant.reply})}\n\n"
                record_operational_event(
                    route="/api/chat/stream",
                    strategy="instant",
                    terminal_outcome="completed",
                    completed=True,
                    failed=False,
                    empty_context_abstained=False,
                    model_abstained=False,
                    is_grounded=False,
                    total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                    generation_latency_ms=0.0,
                    from_in_progress=True,
                )
                terminal_recorded = True
                instant_payload = {
                    "type": "done",
                    "answer": instant.reply,
                    "citations": [],
                    "evidence": [],
                    "model_used": "instant-predefined",
                    "is_grounded": False,
                    "secrets_redacted": [],
                    "knowledge_type": "CONVERSATIONAL",
                    "instant_intent": instant.intent,
                    "retrieval_metrics": {
                        "latency_ms": 0.0,
                        "latency_formatted": "0ms (Instant)",
                        "retrieval_ms": 0.0,
                        "rerank_ms": 0.0,
                        "raes_context_ms": 0.0,
                        "pipeline_total_ms": 0.0,
                        "strategy": "INSTANT (NO LLM)",
                        "chunks": "0 (Retrieval skipped)",
                        "candidate_count": 0,
                        "parent_count": 0,
                    },
                    "raes_telemetry": None,
                }
                yield f"data: {json.dumps(instant_payload)}\n\n"
                yield "data: [DONE]\n\n"
                return

            is_conversational = is_trivial_greeting(req.query)

            # 2. Self-RAG Decision Gate (if enabled and not a trivial greeting)
            self_rag_decision = None
            self_rag_reasoning = ""
            if req.self_rag and not is_conversational:
                gate = SelfRagGate(
                    config=config.self_rag if config.self_rag.enabled else SelfRagConfig(enabled=True)
                )
                sr_result = await loop.run_in_executor(None, lambda: gate.evaluate(req.query))
                self_rag_decision = sr_result.decision.value
                self_rag_reasoning = sr_result.reasoning
                yield f"data: {json.dumps({'type': 'self_rag', 'decision': self_rag_decision, 'reasoning': self_rag_reasoning})}\n\n"

            # 3. Retrieval & Context Assembly (Bypassed if conversational or DIRECT_GENERATE)
            evidence_cards: list[dict[str, Any]] = []
            timings: dict[str, float] = {}
            candidates: list[Any] = []
            context_payload: Any = None
            gateway = UniversalGenerationGateway.from_config(config=config)

            if is_conversational or self_rag_decision == SelfRagDecision.DIRECT_GENERATE.value:
                gw_req = GenerationGatewayRequest(
                    query=req.query,
                    mode="direct_parametric",
                    history=req.history,
                    stream=True,
                )
            else:
                try:
                    yield f"data: {json.dumps({'type': 'status', 'status': 'Retrieving & screening evidence...'})}\n\n"
                    effective_budget = (
                        req.budget if req.budget > 0 else config.context_management.max_tokens
                    )
                    status_queue: asyncio.Queue[str | None] = asyncio.Queue()

                    def _emit_status(msg: str) -> None:
                        loop.call_soon_threadsafe(status_queue.put_nowait, msg)

                    retrieval_future = loop.run_in_executor(
                        None,
                        lambda: retrieve_and_assemble_context(
                            query=req.query,
                            config=config,
                            strategy=req.strategy,
                            rerank=req.rerank,
                            budget=effective_budget,
                            multi_hop=req.multi_hop,
                            status_callback=_emit_status,
                        ),
                    )
                    retrieval_future.add_done_callback(
                        lambda _f: loop.call_soon_threadsafe(status_queue.put_nowait, None)
                    )
                    while True:
                        stage_msg = await status_queue.get()
                        if stage_msg is None:
                            break
                        yield f"data: {json.dumps({'type': 'status', 'status': stage_msg})}\n\n"
                    context_payload, candidates, timings = await retrieval_future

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

                    # 3b. Built-in overview fallback when corpus has no matching chunks for RAES overview queries
                    if not evidence_cards:
                        overview = match_empty_corpus_overview(req.query)
                        if overview is not None:
                            stage_retrieval_ms = round(float(timings.get("retrieval_ms", 0.0)), 1)
                            stage_rerank_ms = round(float(timings.get("rerank_ms", 0.0)), 1)
                            stage_context_ms = round(float(timings.get("context_ms", 0.0)), 1)
                            total_pipeline_ms = round(sum(timings.values()), 1) if timings else 0.0
                            yield f"data: {json.dumps({'type': 'token', 'token': overview})}\n\n"
                            record_operational_event(
                                route="/api/chat/stream",
                                strategy=req.strategy,
                                terminal_outcome="completed",
                                completed=True,
                                failed=False,
                                empty_context_abstained=False,
                                model_abstained=False,
                                is_grounded=False,
                                candidate_count=len(candidates),
                                parent_count=0,
                                timings=timings,
                                total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                                generation_latency_ms=0.0,
                                from_in_progress=True,
                            )
                            terminal_recorded = True
                            overview_payload = {
                                "type": "done",
                                "answer": overview,
                                "citations": [],
                                "evidence": [],
                                "model_used": "built-in-overview",
                                "is_grounded": False,
                                "secrets_redacted": [],
                                "knowledge_type": "SYSTEM_OVERVIEW",
                                "retrieval_metrics": {
                                    "latency_ms": stage_retrieval_ms,
                                    "latency_formatted": f"{stage_retrieval_ms}ms",
                                    "retrieval_ms": stage_retrieval_ms,
                                    "rerank_ms": stage_rerank_ms,
                                    "raes_context_ms": stage_context_ms,
                                    "pipeline_total_ms": total_pipeline_ms,
                                    "strategy": "SYSTEM OVERVIEW (EMPTY CORPUS)",
                                    "chunks": "0 (Built-in overview)",
                                    "candidate_count": len(candidates),
                                    "parent_count": 0,
                                },
                                "raes_telemetry": None,
                            }
                            yield f"data: {json.dumps(overview_payload)}\n\n"
                            yield "data: [DONE]\n\n"
                            return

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
                        terminal_outcome="raes_rejected" if isinstance(sec_exc, RaesEnforcementError) else "gateway_rejected",
                        completed=False,
                        failed=True,
                        total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                        failure_code=code,
                        from_in_progress=True,
                    )
                    terminal_recorded = True
                    logger.warning("Streaming query blocked by security enforcement", error_code=code)
                    err_payload = build_sanitized_error_payload(sec_exc, stage="security_screening")
                    yield f"data: {json.dumps(err_payload)}\n\n"
                    yield "data: [DONE]\n\n"
                    return

            # 4. Stream Synthesis via Universal Generation Gateway (enforces OutputGuard)
            yield f"data: {json.dumps({'type': 'status', 'status': 'Generating & verifying response...'})}\n\n"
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
            grounded_flag = bool(
                response.output_guard_decision.is_grounded
                if response.output_guard_decision is not None
                else True
            )
            if supporting_evidence:
                knowledge_type = "CORPUS_GROUNDED"
            elif is_conversational:
                knowledge_type = "CONVERSATIONAL"
            elif self_rag_decision == "DIRECT_GENERATE":
                knowledge_type = "PARAMETRIC"
            elif is_pii_policy_refusal:
                knowledge_type = "PII_REDACTED"
            elif not evidence_cards:
                knowledge_type = "EMPTY_CORPUS"
            elif grounded_flag and not _is_model_abstention(cleaned_answer, empty_context=False):
                knowledge_type = "RETRIEVED_UNCITED"
            else:
                knowledge_type = "UNGROUNDED_WARNING"

            stage_retrieval_ms = round(float(timings.get("retrieval_ms", 0.0)), 1)
            stage_rerank_ms = round(float(timings.get("rerank_ms", 0.0)), 1)
            stage_context_ms = round(float(timings.get("context_ms", 0.0)), 1)
            total_pipeline_ms = round(sum(timings.values()), 1) if timings else 0.0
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
                    "latency_ms": 0.0,
                    "latency_formatted": "0ms (Conversational)"
                    if is_conversational
                    else "0ms (Parametric)",
                    "retrieval_ms": 0.0,
                    "rerank_ms": 0.0,
                    "raes_context_ms": 0.0,
                    "pipeline_total_ms": 0.0,
                    "strategy": "CONVERSATIONAL" if is_conversational else "DIRECT (SELF-RAG)",
                    "chunks": "0 (Retrieval skipped)" if is_conversational else "0 (Bypassed)",
                    "candidate_count": 0,
                    "parent_count": 0,
                }
                if (is_conversational or self_rag_decision == "DIRECT_GENERATE")
                else {
                    "latency_ms": stage_retrieval_ms,
                    "latency_formatted": f"{stage_retrieval_ms}ms",
                    "retrieval_ms": stage_retrieval_ms,
                    "rerank_ms": stage_rerank_ms,
                    "raes_context_ms": stage_context_ms,
                    "pipeline_total_ms": total_pipeline_ms,
                    "strategy": strategy_label,
                    "chunks": chunks_str,
                    "candidate_count": candidate_count,
                    "parent_count": parent_count,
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
                if not is_conversational
                and self_rag_decision != "DIRECT_GENERATE"
                and gw_req.evidence_bundle is not None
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
            empty_ctx_flag = bool(
                parent_count == 0
                and not is_conversational
                and self_rag_decision != "DIRECT_GENERATE"
            )
            record_operational_event(
                route="/api/chat/stream",
                strategy=req.strategy,
                terminal_outcome="completed",
                completed=True,
                failed=False,
                empty_context_abstained=empty_ctx_flag,
                model_abstained=_is_model_abstention(cleaned_answer, empty_context=empty_ctx_flag),
                withheld=withheld_flag,
                pii_redacted=bool(response.secrets_redacted),
                is_grounded=grounded_flag,
                candidate_count=candidate_count,
                parent_count=parent_count,
                timings=timings,
                total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                generation_latency_ms=gen_ms,
                raes_telemetry=final_telemetry,
                from_in_progress=True,
            )
            try:
                from ragnarok.evidence import EvidenceRegistry

                reg = EvidenceRegistry(
                    get_db_pool(db_path=str(resolve_repo_path(config.secrets.db_path)))
                )
                reg.ensure_schema()
                reg.record_query_execution(
                    query_id=uuid4(),
                    interface="ui",
                    strategy=req.strategy,
                    rerank_enabled=bool(req.rerank),
                    multi_hop_enabled=bool(req.multi_hop),
                    model_used=model_used,
                    fallback_triggered=bool(fallback_triggered),
                    terminal_outcome="completed",
                    retrieval_ms=stage_retrieval_ms,
                    rerank_ms=stage_rerank_ms,
                    raes_context_ms=stage_context_ms,
                    generation_ms=round(gen_ms, 2),
                    total_latency_ms=round((time.perf_counter() - req_start) * 1000.0, 2),
                    candidates_count=candidate_count,
                    selected_parents_count=parent_count,
                    withheld=bool(withheld_flag),
                    secrets_redacted_count=len(response.secrets_redacted or []),
                    gateway_bundle_hash=(
                        final_telemetry.get("raes_opt_config_sha256")
                        if isinstance(final_telemetry, dict)
                        else None
                    ),
                )
            except Exception:
                pass
            terminal_recorded = True

            from ragnarok.generation.citations import compute_citation_coverage
            from ragnarok.guardrails.output_guard import (
                build_provenance_receipt,
                verify_numeric_citation_integrity,
            )

            citation_coverage = (
                compute_citation_coverage(cleaned_answer) if supporting_evidence else None
            )

            unverified_numbers = (
                verify_numeric_citation_integrity(
                    cleaned_answer, [str(e.get("content", "")) for e in supporting_evidence]
                )
                if supporting_evidence
                else []
            )
            provenance_receipt = (
                build_provenance_receipt(
                    query=req.query,
                    evidence_cards=supporting_evidence,
                    citations=citations_data,
                    model_used=model_used,
                )
                if supporting_evidence
                else None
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
                "unverified_numbers": unverified_numbers,
                "provenance_receipt": provenance_receipt,
                "citation_coverage": citation_coverage,
            }
            yield f"data: {json.dumps(done_payload)}\n\n"
            yield "data: [DONE]\n\n"

        except (asyncio.CancelledError, GeneratorExit):
            if not terminal_recorded:
                record_operational_event(
                    route="/api/chat/stream",
                    strategy=req.strategy,
                    terminal_outcome="cancelled",
                    completed=False,
                    failed=True,
                    total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                    failure_code="STREAM_CANCELLED",
                    from_in_progress=True,
                )
                terminal_recorded = True
            raise
        except Exception as exc:
            code, safe_msg = sanitize_error_code_and_message(exc)
            if not terminal_recorded:
                outcome = (
                    "raes_rejected"
                    if isinstance(exc, RaesEnforcementError)
                    else (
                        "gateway_rejected"
                        if isinstance(exc, GatewaySecurityViolation)
                        else ("provider_failed" if isinstance(exc, RuntimeError) else "internal_failed")
                    )
                )
                record_operational_event(
                    route="/api/chat/stream",
                    strategy=req.strategy,
                    terminal_outcome=outcome,
                    completed=False,
                    failed=True,
                    total_latency_ms=(time.perf_counter() - req_start) * 1000.0,
                    failure_code=code,
                    from_in_progress=True,
                )
                terminal_recorded = True
            logger.error(
                "Error during streaming generation",
                error_code=code,
                error_type=type(exc).__name__,
            )
            err_payload = build_sanitized_error_payload(exc, stage="generation")
            yield f"data: {json.dumps(err_payload)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.delete("/library")
def clear_library() -> dict[str, Any]:
    """Purge all indexed documents, chunks, indexes, and quarantine files."""
    from ragnarok.storage.database import clear_library_corpus

    config = load_config()
    try:
        result = clear_library_corpus(
            db_path=resolve_repo_path(config.secrets.db_path),
            bm25_path=resolve_repo_path("data/indexes/bm25"),
            dense_path=resolve_repo_path("data/indexes/dense"),
            quarantine_path=resolve_repo_path(config.guardrails.quarantine_directory),
            extra_dirs=(
                resolve_repo_path(config.indexing.tantivy_dir),
                resolve_repo_path(config.indexing.usearch_path).parent,
                resolve_repo_path("data/parsed"),
                resolve_repo_path("data/raw"),
                resolve_repo_path("data/staging"),
                resolve_repo_path("data/uploads"),
            ),
        )
        return {"status": "cleared", **result}
    except Exception as exc:
        logger.error("Failed to clear library", error=str(exc))
        raise HTTPException(
            status_code=500, detail="Failed to clear the document library."
        ) from exc


@router.delete("/documents/{document_id}")
async def delete_document_by_id(document_id: str) -> dict[str, Any]:
    """Delete a specific document and its chunks from DuckDB and sync search indexes."""
    from uuid import UUID

    try:
        doc_uuid = UUID(document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid document_id UUID.") from exc

    config = load_config()
    pool = get_db_pool(db_path=config.secrets.db_path)
    repo = RelationalRepository(pool)
    vector_keys, _ = repo.get_document_index_keys(doc_uuid)
    deleted = repo.delete_document(doc_uuid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")

    from ragnarok.indexing.reindexer import ReindexService
    from ragnarok.retrieval.pipeline import clear_index_cache

    clear_index_cache()
    reindexer = ReindexService(repository=repo, config=config)
    loop = asyncio.get_running_loop()
    count = await loop.run_in_executor(
        None, lambda: reindexer.delete_document_from_indexes(doc_uuid, vector_keys)
    )
    return {
        "status": "deleted",
        "document_id": str(doc_uuid),
        "indexed_chunks": count,
    }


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
    """Rebuilds lexical and dense search indexes from all stored chunks in DuckDB."""
    config = load_config()
    try:
        pool = get_db_pool(db_path=config.secrets.db_path)
        repo = RelationalRepository(pool)
        from ragnarok.indexing.reindexer import ReindexService

        reindexer = ReindexService(repository=repo, config=config)
        loop = asyncio.get_running_loop()
        count = await loop.run_in_executor(None, reindexer.reindex_all)
        use_tantivy_usearch = (
            config.indexing.backend == "tantivy_usearch" and not config.raes.enabled
        )
        engine_label = "Tantivy and USearch INT8" if use_tantivy_usearch else "BM25s and TurboVec"
        return {
            "status": "success",
            "indexed_chunks": count,
            "message": f"Successfully reindexed {count} chunks into {engine_label}.",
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
            total_corpus_chunks = await loop.run_in_executor(
                None, lambda: pipeline.reindex_document(doc.document_id)
            )
            doc_chunks = len(repo.get_child_chunks(doc.document_id))
            if config.raes.enabled:
                def _prescore_doc() -> None:
                    try:
                        import hashlib
                        from ragnarok.evidence import EvidenceRegistry, compute_normalized_passage_hash
                        from ragnarok.guardrails.normalization import normalize_for_injection_classifier
                        from ragnarok.raes.raes_opt_config import get_shared_raes_opt_components

                        parents = repo.get_parent_chunks(doc.document_id)
                        if not parents:
                            return
                        comp = get_shared_raes_opt_components(local_files_only=True)
                        fp = comp.get("feature_pipeline")
                        inj_cls = getattr(fp, "injection_classifier", None)
                        if fp is None or inj_cls is None or not hasattr(fp, "prewarm_injection_cache"):
                            return
                        reg = EvidenceRegistry(pool)
                        reg.ensure_schema()
                        all_j10_texts = (
                            fp.collect_j10_texts([p.content for p in parents])
                            if hasattr(fp, "collect_j10_texts")
                            else [normalize_for_injection_classifier(p.content) for p in parents]
                        )
                        fp.prewarm_injection_cache(all_j10_texts)
                        m_id = str(getattr(inj_cls, "model_name", "") or "")
                        m_rev = str(getattr(inj_cls, "revision", "main") or "main")
                        entries = []
                        for n_txt in all_j10_texts:
                            if n_txt and n_txt in fp._injection_score_cache and m_id:
                                n_hash = compute_normalized_passage_hash(n_txt)
                                c_key = hashlib.sha256(f"{n_hash}:{m_id}:{m_rev}".encode("utf-8")).hexdigest()
                                entries.append((c_key, n_hash, m_id, m_rev, float(fp._injection_score_cache[n_txt])))
                        if entries:
                            reg.put_injection_cache_batch(entries)
                    except Exception:
                        pass

                await loop.run_in_executor(None, _prescore_doc)
        else:
            total_corpus_chunks = await loop.run_in_executor(None, pipeline.reindex)
            doc_chunks = total_corpus_chunks

        return {
            "status": "success",
            "message": f"Successfully ingested and synced '{display_name}' ({doc_chunks} chunks indexed and ready).",
            "document_id": str(doc.document_id) if doc else None,
            "filename": display_name,
            "indexed_chunks": doc_chunks,
            "total_corpus_chunks": total_corpus_chunks,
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
    health = inspect_corpus_and_index_health(
        db_path=resolve_repo_path(cfg.secrets.db_path),
        bm25_path=resolve_repo_path("data/indexes/bm25"),
        dense_path=resolve_repo_path("data/indexes/dense"),
        quarantine_path=resolve_repo_path(cfg.guardrails.quarantine_directory),
    )

    return {
        "schema_version": "raes-opt-metrics-v1",
        "system": {
            "app_name": cfg.general.app_name,
            "environment": cfg.general.environment,
            "architecture": "RAES-OPT",
            "indexing_backend": cfg.indexing.backend,
            "config_sha256": readiness.get("config_sha256"),
            "raes_opt_ready": bool(readiness.get("raes_opt_ready")),
            "corpus_ready": bool(health["corpus_ready"]),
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
            "db_status": health["db_status"],
            "db_error": health["db_error"],
            "db_size_bytes": health["db_size_bytes"],
            "document_count": health["document_count"],
            "parent_chunk_count": health["parent_chunk_count"],
            "child_chunk_count": health["child_chunk_count"],
            "quarantine_count": health["quarantine_count"],
            "bm25_index_ready": health["bm25_index_ready"],
            "bm25_index_detail": health["bm25_index_detail"],
            "dense_index_ready": health["dense_index_ready"],
            "dense_index_detail": health["dense_index_detail"],
            "corpus_ready": health["corpus_ready"],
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
