"""Synchronous query and SSE streaming chat routes."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from uuid import uuid4

import structlog
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from ragnarok.api.routers.shared import QueryRequest
from ragnarok.core.config import SelfRagConfig
from ragnarok.core.exceptions import RaesEnforcementError
from ragnarok.core.telemetry import (
    begin_operational_request,
    build_sanitized_error_payload,
    enrich_telemetry_with_gateway,
    record_operational_event,
    sanitize_error_code_and_message,
)
from ragnarok.gateway import (
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    resolve_gateway_bundle_and_registry,
)
from ragnarok.guardrails import format_guardrail_refusal
from ragnarok.retrieval.self_rag import SelfRagDecision

logger = structlog.get_logger(__name__)
router = APIRouter()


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
    import ragnarok.api.routes as _routes

    req_start = time.perf_counter()
    begin_operational_request()
    config = _routes.load_config()
    guard_service = _routes._get_shared_guardrails(config)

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
        gate = _routes.SelfRagGate(
            config=config.self_rag if config.self_rag.enabled else SelfRagConfig(enabled=True)
        )
        sr_result = gate.evaluate(req.query)
        self_rag_decision = sr_result.decision.value
        self_rag_reasoning = sr_result.reasoning

    if self_rag_decision == SelfRagDecision.DIRECT_GENERATE.value:
        try:
            gateway = _routes.UniversalGenerationGateway.from_config(config=config)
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
        context_payload, candidates, timings = _routes.retrieve_and_assemble_context(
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
        gateway = _routes.UniversalGenerationGateway.from_config(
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
    import ragnarok.api.routes as _routes

    req_start = time.perf_counter()
    begin_operational_request()
    config = _routes.load_config()
    guard_service = _routes._get_shared_guardrails(config)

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
                gate = _routes.SelfRagGate(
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
            gateway = _routes.UniversalGenerationGateway.from_config(config=config)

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
                        lambda: _routes.retrieve_and_assemble_context(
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
                    gateway = _routes.UniversalGenerationGateway.from_config(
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
            async for event in gateway.execute_stream(gw_req, stream_fn=_routes.stream_with_fallback):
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
                    _routes.get_db_pool(db_path=str(_routes.resolve_repo_path(config.secrets.db_path)))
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


