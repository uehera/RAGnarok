"""
Universal Generation Gateway Service.

Single enforcement boundary for all LLM synthesis (API sync, API SSE stream,
CLI query, CLI chat REPL, and Self-RAG direct parametric generation).
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import AsyncIterator
from typing import Any

import structlog
from rich.console import Console

from ragnarok.context.contract import AssembledContextPayload
from ragnarok.core.config import AppConfig, load_config
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.gateway.contract import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    GenerationGatewayResult,
)
from ragnarok.generation.citations import resolve_citations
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
        hash_parts: list[str] = []
        for block in context_payload.context_blocks:
            p_hash = compute_normalized_passage_hash(block.content)
            hash_parts.append(f"{block.parent_chunk_id}:{p_hash}")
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
        snapshot_hash = hashlib.sha256("|".join(hash_parts).encode("utf-8")).hexdigest()
        return GatewayEvidenceBundle(
            context_payload=context_payload,
            items=items,
            version_snapshot_hash=snapshot_hash,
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

        selected_items = [item for item in request.evidence_bundle.items if item.selected]
        for item in selected_items:
            if not item.admitted:
                raise GatewaySecurityViolation(
                    f"Unadmitted evidence item {item.evidence_id} blocked at Universal Generation Gateway."
                )
            if not item.version_valid:
                raise GatewaySecurityViolation(
                    f"Version-invalid evidence item {item.evidence_id} blocked at Universal Generation Gateway."
                )

        # Verify passage hashes against context_blocks
        block_hashes = {
            block.parent_chunk_id: compute_normalized_passage_hash(block.content)
            for block in request.evidence_bundle.context_payload.context_blocks
        }
        for item in selected_items:
            actual_hash = block_hashes.get(item.evidence_id)
            if actual_hash is not None and actual_hash != item.normalized_passage_hash:
                raise GatewaySecurityViolation(
                    f"Content tampering detected for evidence {item.evidence_id}: hash mismatch."
                )
            if self.evidence_registry is not None and not self.evidence_registry.verify_version(
                evidence_id=item.evidence_id,
                content_version=item.content_version,
                normalized_passage_hash=item.normalized_passage_hash,
            ):
                raise GatewaySecurityViolation(
                    f"EvidenceRegistry exact-version validation failed for {item.evidence_id} v{item.content_version}."
                )

        return len(selected_items), True, True

    async def execute_async(self, request: GenerationGatewayRequest) -> GenerationGatewayResult:
        """Executes guarded generation (grounded or direct parametric) asynchronously."""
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
        orig_grounding = self.output_guard.config.enable_grounding_check
        try:
            self.output_guard.config = self.output_guard.config.model_copy(
                update={"enable_grounding_check": False}
            )
            decision = self.output_guard.validate(text=raw_text, context=None)
        finally:
            self.output_guard.config = self.output_guard.config.model_copy(
                update={"enable_grounding_check": orig_grounding}
            )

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

        start_time = time.perf_counter()
        first_token_time: float | None = None
        raw_chunks: list[str] = []
        stream_sanitizer = SpeculativeStreamSanitizer(window_size=64)

        token_stream, model_used, fallback_triggered = await active_stream_fn(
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
            raw_chunks.append(token)
            safe_token = stream_sanitizer.feed(token)
            if safe_token:
                yield {"type": "token", "token": safe_token}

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
        else:
            output_decision = self.output_guard.validate(text=raw_text, context=context_text)

        final_answer = output_decision.redacted_text
        valid_citations, ghost_citations = (
            resolve_citations(text=final_answer, provenance_map=provenance)
            if request.mode == "grounded_rag"
            else ([], [])
        )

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
