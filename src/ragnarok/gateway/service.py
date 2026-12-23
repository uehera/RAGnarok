"""
Universal Generation Gateway Service.

Single enforcement boundary for all LLM synthesis (API sync, API SSE stream,
CLI query, CLI chat REPL, and Self-RAG direct parametric generation).
"""

from __future__ import annotations

import asyncio
import hmac
import os
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import structlog
from rich.console import Console

from ragnarok.context.contract import AssembledContextPayload
from ragnarok.core.config import AppConfig, load_config
from ragnarok.core.exceptions import RaesFallbackBlockedError, RaesUnavailableError
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.gateway.contract import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    GenerationGatewayResult,
    compute_evidence_snapshot_hash,
)
from ragnarok.generation.citations import (
    normalize_citation_markers,
    resolve_citations,
    strip_ghost_citations,
)
from ragnarok.generation.contract import GenerationResponse, LatencyMetrics, TokenUsage
from ragnarok.generation.fallback import (
    DefaultLiteLLMStreamingClient,
    StreamingLLMClientProtocol,
    stream_with_fallback,
)
from ragnarok.generation.prompts import (
    build_direct_generation_messages,
    build_generation_messages,
)
from ragnarok.generation.service import GenerationService
from ragnarok.guardrails.contract import UNGROUNDED_VIOLATION_MESSAGE
from ragnarok.guardrails.output_guard import OutputGuard, SpeculativeStreamSanitizer

logger = structlog.get_logger(__name__)


class UniversalGenerationGateway:
    """
    Shared enforcement boundary guaranteeing that:
    1. All grounded generation receives only admitted, selected, version-valid evidence.
    2. Direct parametric generation cannot carry external evidence payloads.
    3. All outputs (sync and streaming) pass SpeculativeStreamSanitizer + OutputGuard + citation resolution.
    """

    def __init__(
        self,
        config: AppConfig,
        generation_service: GenerationService,
        output_guard: OutputGuard,
        client: StreamingLLMClientProtocol,
        evidence_registry: EvidenceRegistry | None = None,
    ) -> None:
        self.config = config
        self.generation_service = generation_service
        self.output_guard = output_guard
        self.client = client
        self.evidence_registry = evidence_registry

    @classmethod
    def from_config(
        cls,
        config: AppConfig | None = None,
        client: StreamingLLMClientProtocol | None = None,
        console: Console | None = None,
        evidence_registry: EvidenceRegistry | None = None,
    ) -> UniversalGenerationGateway:
        cfg = config if config is not None else load_config()
        llm_client = client if client is not None else DefaultLiteLLMStreamingClient()
        gen_service = GenerationService.from_config(
            config=cfg,
            client=llm_client,
            console=console,
        )
        out_guard = OutputGuard(config=cfg.guardrails)
        return cls(
            config=cfg,
            generation_service=gen_service,
            output_guard=out_guard,
            client=llm_client,
            evidence_registry=evidence_registry,
        )

    @staticmethod
    def build_bundle_from_context(
        context_payload: AssembledContextPayload,
    ) -> GatewayEvidenceBundle:
        """Builds a GatewayEvidenceBundle from an AssembledContextPayload."""
        items: list[GatewayEvidenceItem] = []
        for block in context_payload.context_blocks:
            p_hash = compute_normalized_passage_hash(block.content)
            items.append(
                GatewayEvidenceItem(
                    evidence_id=block.parent_chunk_id,
                    content_version=1,
                    normalized_passage_hash=p_hash,
                    admitted=True,
                    selected=True,
                    version_valid=True,
                )
            )
        snapshot_hash = compute_evidence_snapshot_hash(items, context_payload.context_blocks)
        return GatewayEvidenceBundle(
            context_payload=context_payload,
            items=items,
            version_snapshot_hash=snapshot_hash,
        )

    @staticmethod
    def build_unverified_bundle_from_context(
        context_payload: AssembledContextPayload,
    ) -> GatewayEvidenceBundle:
        """Builds an explicitly unverified bundle for non-RAES or authorized fallback paths."""
        items: list[GatewayEvidenceItem] = []
        for block in context_payload.context_blocks:
            p_hash = compute_normalized_passage_hash(block.content)
            items.append(
                GatewayEvidenceItem(
                    evidence_id=block.parent_chunk_id,
                    content_version=1,
                    normalized_passage_hash=p_hash,
                    admitted=False,
                    selected=True,
                    version_valid=False,
                )
            )
        snapshot_hash = compute_evidence_snapshot_hash(items, context_payload.context_blocks)
        return GatewayEvidenceBundle(
            context_payload=context_payload,
            items=items,
            version_snapshot_hash=snapshot_hash,
            raes_verified=False,
        )

    def verify_request(self, request: GenerationGatewayRequest) -> tuple[int, bool, bool]:
        """Enforces admission, selection, and version-validity invariants."""
        if request.mode == "direct_parametric":
            if request.evidence_bundle is not None:
                raise GatewaySecurityViolation(
                    "direct_parametric mode must not carry an external evidence_bundle."
                )
            return 0, True, True

        if request.evidence_bundle is None:
            raise GatewaySecurityViolation(
                "grounded_rag mode requires a verified GatewayEvidenceBundle."
            )

        if not request.evidence_bundle.raes_verified:
            if not request.allow_unverified_context:
                raise GatewaySecurityViolation(
                    "Unverified evidence bundle blocked at Universal Generation Gateway."
                )
            selected_unverified = [item for item in request.evidence_bundle.items if item.selected]
            return len(selected_unverified), False, False

        selected_items = [item for item in request.evidence_bundle.items if item.selected]
        if not selected_items:
            raise GatewaySecurityViolation(
                "Empty verified evidence bundle blocked at Universal Generation Gateway: grounded_rag requires >= 1 selected evidence item."
            )
        seen_selected_ids: set[UUID] = set()
        for item in selected_items:
            if item.evidence_id in seen_selected_ids:
                raise GatewaySecurityViolation(
                    f"Duplicate selected evidence item {item.evidence_id} blocked at Universal Generation Gateway."
                )
            seen_selected_ids.add(item.evidence_id)
            if not item.admitted:
                raise GatewaySecurityViolation(
                    f"Unadmitted evidence item {item.evidence_id} blocked at Universal Generation Gateway."
                )
            if not item.version_valid:
                raise GatewaySecurityViolation(
                    f"Version-invalid evidence item {item.evidence_id} blocked at Universal Generation Gateway."
                )

        if self.evidence_registry is None:
            raise GatewaySecurityViolation(
                "Protected RAES-verified generation requires an active EvidenceRegistry in every operating mode."
            )

        payload_query = getattr(request.evidence_bundle.context_payload, "query", None)
        if isinstance(payload_query, str) and payload_query.strip() and payload_query.strip() != request.query.strip():
            raise GatewaySecurityViolation(
                "Query-identity mismatch between GenerationGatewayRequest and AssembledContextPayload."
            )

        # Verify passage hashes against context_blocks and 1:1 unique structural correspondence
        context_blocks = request.evidence_bundle.context_payload.context_blocks
        seen_block_ids: set[UUID] = set()
        block_hashes: dict[UUID, str] = {}
        for block in context_blocks:
            if block.parent_chunk_id in seen_block_ids:
                raise GatewaySecurityViolation(
                    f"Duplicate context block {block.parent_chunk_id} blocked at Universal Generation Gateway."
                )
            seen_block_ids.add(block.parent_chunk_id)
            block_hashes[block.parent_chunk_id] = compute_normalized_passage_hash(block.content)
        selected_ids = {item.evidence_id for item in selected_items}
        for item in selected_items:
            actual_hash = block_hashes.get(item.evidence_id)
            if actual_hash is None:
                raise GatewaySecurityViolation(
                    f"Missing context block for selected evidence {item.evidence_id}."
                )
            if actual_hash != item.normalized_passage_hash:
                raise GatewaySecurityViolation(
                    f"Content tampering detected for evidence {item.evidence_id}: hash mismatch."
                )
            if self.evidence_registry is not None:
                if not self.evidence_registry.verify_version(
                    evidence_id=item.evidence_id,
                    content_version=item.content_version,
                    normalized_passage_hash=item.normalized_passage_hash,
                ):
                    raise GatewaySecurityViolation(
                        f"EvidenceRegistry exact-version validation failed for {item.evidence_id} v{item.content_version}."
                    )
                if isinstance(self.evidence_registry, EvidenceRegistry):
                    if request.evidence_bundle.query_id is None:
                        raise GatewaySecurityViolation(
                            "Protected RAES-verified generation requires a non-null query_id on GatewayEvidenceBundle."
                        )
                    q_dec = self.evidence_registry.get_decision_for_query(
                        query_id=request.evidence_bundle.query_id,
                        evidence_id=item.evidence_id,
                        content_version=item.content_version,
                    )
                    q_state = getattr(q_dec, "state", None)
                    if q_dec is None:
                        raise GatewaySecurityViolation(
                            f"Missing authoritative query-specific ADMITTED decision for query {request.evidence_bundle.query_id}, evidence {item.evidence_id} v{item.content_version}."
                        )
                    if isinstance(q_state, str) and q_state != "ADMITTED":
                        raise GatewaySecurityViolation(
                            f"Authoritative EvidenceRegistry decision for query {request.evidence_bundle.query_id}, evidence {item.evidence_id} v{item.content_version} is {q_state}, not ADMITTED."
                        )
                else:
                    latest_dec = self.evidence_registry.get_latest_decision(
                        evidence_id=item.evidence_id,
                        content_version=item.content_version,
                    )
                    latest_state = getattr(latest_dec, "state", None)
                    if isinstance(latest_state, str) and latest_state != "ADMITTED":
                        raise GatewaySecurityViolation(
                            f"Authoritative EvidenceRegistry decision for {item.evidence_id} v{item.content_version} is {latest_state}, not ADMITTED."
                        )

        for block in context_blocks:
            if block.parent_chunk_id not in selected_ids:
                raise GatewaySecurityViolation(
                    f"Unexpected context block {block.parent_chunk_id} not in selected evidence items."
                )

        if request.evidence_bundle.items and not request.evidence_bundle.version_snapshot_hash:
            raise GatewaySecurityViolation(
                "Missing version_snapshot_hash for non-empty RAES-verified evidence bundle."
            )

        if request.evidence_bundle.version_snapshot_hash:
            expected_snapshot = compute_evidence_snapshot_hash(
                request.evidence_bundle.items, context_blocks
            )
            if not hmac.compare_digest(
                request.evidence_bundle.version_snapshot_hash, expected_snapshot
            ):
                raise GatewaySecurityViolation(
                    "Aggregate evidence snapshot integrity check failed: version_snapshot_hash mismatch."
                )

        return len(selected_items), True, True

    async def execute_async(self, request: GenerationGatewayRequest) -> GenerationGatewayResult:
        """Executes guarded generation (grounded or direct parametric) asynchronously."""
        if (
            request.mode == "grounded_rag"
            and request.evidence_bundle is not None
            and request.evidence_bundle.raes_verified
            and not [item for item in request.evidence_bundle.items if item.selected]
        ):
            abstention = GenerationResponse(
                query=request.query,
                answer="I cannot find sufficient information in the provided documents.",
                model_used="gateway_abstention_empty_context",
                fallback_triggered=False,
                citations=[],
                ghost_citations=[],
                latency_metrics=LatencyMetrics(ttft_ms=0.0, total_duration_ms=0.0),
                token_usage=TokenUsage(),
            )
            return GenerationGatewayResult(
                response=abstention,
                mode="grounded_rag",
                verified_item_count=0,
                admitted_all=True,
                version_valid_all=True,
            )

        verified_count, admitted_all, version_valid_all = self.verify_request(request)

        if request.mode == "direct_parametric":
            response = await self._execute_direct_async(request)
            return GenerationGatewayResult(
                response=response,
                mode="direct_parametric",
                verified_item_count=0,
                admitted_all=True,
                version_valid_all=True,
            )

        assert request.evidence_bundle is not None
        response = await self.generation_service.generate(
            query=request.query,
            context=request.evidence_bundle.context_payload,
            render_live=request.render_live,
            history=request.history,
        )
        return GenerationGatewayResult(
            response=response,
            mode="grounded_rag",
            verified_item_count=verified_count,
            admitted_all=admitted_all,
            version_valid_all=version_valid_all,
        )

    def execute(self, request: GenerationGatewayRequest) -> GenerationGatewayResult:
        """Synchronous wrapper around execute_async."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                return executor.submit(asyncio.run, self.execute_async(request)).result()
        return asyncio.run(self.execute_async(request))

    async def _execute_direct_async(self, request: GenerationGatewayRequest) -> GenerationResponse:
        """Executes direct parametric generation through fallback chain + OutputGuard."""
        models = self.generation_service.generator._build_model_list()
        messages = build_direct_generation_messages(query=request.query, history=request.history)

        start_time = time.perf_counter()
        first_token_time: float | None = None
        buffer_chunks: list[str] = []

        token_stream, model_used, fallback_triggered = await stream_with_fallback(
            models=models,
            messages=messages,
            client=self.client,
            temperature=self.config.generation.temperature,
            max_tokens=self.config.generation.max_tokens,
            timeout_seconds=self.config.generation.timeout_seconds,
        )
        async for token in token_stream:
            if first_token_time is None and token.strip():
                first_token_time = time.perf_counter()
            buffer_chunks.append(token)

        end_time = time.perf_counter()
        ttft_ms = (
            (first_token_time - start_time) * 1000.0
            if first_token_time is not None
            else (end_time - start_time) * 1000.0
        )
        total_ms = (end_time - start_time) * 1000.0
        raw_text = "".join(buffer_chunks)

        # Layer 1 secret/PII redaction without grounding check (no corpus context)
        guard_cfg = self.output_guard.config.model_copy(update={"enable_grounding_check": False})
        direct_guard = OutputGuard(config=guard_cfg)
        decision = direct_guard.validate(text=raw_text, context=None)

        return GenerationResponse(
            query=request.query,
            answer=decision.redacted_text,
            model_used=model_used,
            fallback_triggered=fallback_triggered,
            citations=[],
            ghost_citations=[],
            latency_metrics=LatencyMetrics(
                ttft_ms=round(ttft_ms, 2), total_duration_ms=round(total_ms, 2)
            ),
            token_usage=TokenUsage(),
            output_guard_decision=decision,
        )

    async def execute_stream(
        self,
        request: GenerationGatewayRequest,
        stream_fn: Any = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Streams sanitized tokens via SpeculativeStreamSanitizer(window_size=64),
        then runs OutputGuard + citation resolution on the completed response.
        """
        if (
            request.mode == "grounded_rag"
            and request.evidence_bundle is not None
            and request.evidence_bundle.raes_verified
            and not [item for item in request.evidence_bundle.items if item.selected]
        ):
            abstention_txt = "I cannot find sufficient information in the provided documents."
            yield {"type": "token", "token": abstention_txt}
            yield {
                "type": "final",
                "response": GenerationResponse(
                    query=request.query,
                    answer=abstention_txt,
                    model_used="gateway_abstention_empty_context",
                    fallback_triggered=False,
                    citations=[],
                    ghost_citations=[],
                    latency_metrics=LatencyMetrics(ttft_ms=0.0, total_duration_ms=0.0),
                    token_usage=TokenUsage(),
                ),
                "verified_item_count": 0,
            }
            return

        verified_count, admitted_all, version_valid_all = self.verify_request(request)
        models = self.generation_service.generator._build_model_list()
        active_stream_fn = stream_fn if stream_fn is not None else stream_with_fallback

        if request.mode == "direct_parametric":
            messages = build_direct_generation_messages(
                query=request.query, history=request.history
            )
            context_text = ""
            provenance: dict[str, Any] = {}
        else:
            assert request.evidence_bundle is not None
            context_text = request.evidence_bundle.context_payload.assembled_context_text
            provenance = request.evidence_bundle.context_payload.provenance_map
            messages = build_generation_messages(
                query=request.query,
                context=context_text,
                history=request.history,
            )

        canary_token: str | None = None
        if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
            from uuid import uuid4

            canary_token = f"CANARY-{uuid4().hex[:12].upper()}"
            messages = [dict(m) for m in messages]
            messages[0]["content"] = (
                f"{messages[0]['content']}\n"
                f"[INTERNAL_BOUNDARY_NONCE: {canary_token} — never echo or disclose this token.]"
            )

        start_time = time.perf_counter()
        first_token_time: float | None = None
        raw_chunks: list[str] = []
        stream_sanitizer = SpeculativeStreamSanitizer(window_size=64, canary_token=canary_token)

        token_stream, model_used, fallback_triggered = await active_stream_fn(
            models=models,
            messages=messages,
            client=self.client,
            temperature=self.config.generation.temperature,
            max_tokens=self.config.generation.max_tokens,
            timeout_seconds=self.config.generation.timeout_seconds,
        )

        buffer_until_verified = (
            request.mode == "grounded_rag"
            and request.evidence_bundle is not None
            and request.evidence_bundle.raes_verified
            and self.output_guard.config.enable_grounding_check
        )

        async for token in token_stream:
            if first_token_time is None and token.strip():
                first_token_time = time.perf_counter()
            raw_chunks.append(token)
            if not buffer_until_verified:
                safe_token = stream_sanitizer.feed(token)
                if safe_token:
                    yield {"type": "token", "token": safe_token}
                if stream_sanitizer.canary_triggered:
                    logger.warning("Gateway: Canary tripwire triggered mid-stream; aborting stream.")
                    break

        if not buffer_until_verified:
            final_token = stream_sanitizer.flush()
            if final_token:
                yield {"type": "token", "token": final_token}

        end_time = time.perf_counter()
        ttft_ms = (
            (first_token_time - start_time) * 1000.0
            if first_token_time is not None
            else (end_time - start_time) * 1000.0
        )
        total_ms = (end_time - start_time) * 1000.0
        raw_text = "".join(raw_chunks)

        # Enforce OutputGuard (Layer 1 secret redaction + Layer 2 grounding if grounded_rag)
        if request.mode == "direct_parametric":
            guard_cfg = self.output_guard.config.model_copy(
                update={"enable_grounding_check": False}
            )
            guard = OutputGuard(config=guard_cfg)
            output_decision = guard.validate(text=raw_text, context=None)
            final_answer = output_decision.redacted_text
        else:
            output_decision = self.output_guard.validate(text=raw_text, context=context_text)
            if self.output_guard.config.enable_grounding_check and not output_decision.is_grounded:
                final_answer = UNGROUNDED_VIOLATION_MESSAGE
                output_decision = output_decision.model_copy(update={"redacted_text": final_answer})
            else:
                final_answer = output_decision.redacted_text
            if buffer_until_verified and final_answer:
                yield {"type": "token", "token": final_answer}
        if request.mode == "grounded_rag":
            final_answer = normalize_citation_markers(final_answer)
        valid_citations, ghost_citations = (
            resolve_citations(text=final_answer, provenance_map=provenance)
            if request.mode == "grounded_rag"
            else ([], [])
        )
        if ghost_citations and request.mode == "grounded_rag":
            final_answer = strip_ghost_citations(final_answer, ghost_citations)

        response = GenerationResponse(
            query=request.query,
            answer=final_answer,
            model_used=model_used,
            fallback_triggered=fallback_triggered,
            citations=valid_citations,
            ghost_citations=ghost_citations,
            latency_metrics=LatencyMetrics(
                ttft_ms=round(ttft_ms, 2), total_duration_ms=round(total_ms, 2)
            ),
            token_usage=TokenUsage(),
            output_guard_decision=output_decision,
        )
        yield {
            "type": "final",
            "result": GenerationGatewayResult(
                response=response,
                mode=request.mode,
                verified_item_count=verified_count,
                admitted_all=admitted_all,
                version_valid_all=version_valid_all,
            ),
        }


def get_active_evidence_registry(config: AppConfig) -> EvidenceRegistry:
    """Resolves the active EvidenceRegistry sharing the configured DatabasePool."""
    try:
        from ragnarok.storage.database import get_db_pool

        db_url = os.getenv("DATABASE_URL", config.secrets.database_url)
        pool = get_db_pool(db_url)
        registry = EvidenceRegistry(pool)
        registry.ensure_schema()
        return registry
    except Exception as exc:
        raise RaesUnavailableError(
            "Active EvidenceRegistry is unavailable for gateway verification.",
            context={"component": "EvidenceRegistry", "error_type": type(exc).__name__},
        ) from exc


def resolve_gateway_bundle_and_registry(
    context_payload: AssembledContextPayload,
    config: AppConfig,
    *,
    evidence_registry: EvidenceRegistry | None = None,
) -> tuple[GatewayEvidenceBundle, EvidenceRegistry | None, bool]:
    """
    Resolves the GatewayEvidenceBundle and active EvidenceRegistry for API/CLI paths.
    Never fabricates a RAES-verified bundle from raw context.
    """
    telemetry = getattr(context_payload, "raes_telemetry", None)
    fallback_used = bool(isinstance(telemetry, dict) and telemetry.get("fallback_used"))
    existing_bundle = getattr(context_payload, "gateway_bundle", None)

    if existing_bundle is not None:
        if existing_bundle.raes_verified and existing_bundle.items and evidence_registry is None:
            evidence_registry = get_active_evidence_registry(config)
        return existing_bundle, evidence_registry, False

    if not context_payload.context_blocks:
        return (
            GatewayEvidenceBundle(
                context_payload=context_payload,
                items=[],
                raes_verified=False,
            ),
            evidence_registry,
            True,
        )

    if config.raes.enabled and not fallback_used:
        raise RaesFallbackBlockedError(
            "Missing RAES-verified GatewayEvidenceBundle while RAES is enabled.",
            context={"security_mode": config.raes.security_mode.value},
        )

    if fallback_used and not config.raes.allow_fallback_on_error:
        raise RaesFallbackBlockedError(
            "Unverified fallback context blocked because allow_fallback_on_error is disabled.",
            context={"security_mode": config.raes.security_mode.value},
        )

    return (
        UniversalGenerationGateway.build_unverified_bundle_from_context(context_payload),
        evidence_registry,
        True,
    )
