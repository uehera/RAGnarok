"""P6.2 Single-Model Policy Enforcement and Streaming Token-Usage Capture."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from pydantic import BaseModel, Field

from ragnarok.core.config import AppConfig
from ragnarok.generation.fallback import DefaultLiteLLMStreamingClient, StreamingLLMClientProtocol

APPROVED_P6_2_MODEL = "groq/qwen/qwen3.8-27b"
APPROVED_P6_2_PROVIDER = "groq"


class SingleModelPolicyError(RuntimeError):
    """Raised when P6.2 single-model or no-fallback constraints are violated."""


class P62SingleModelPolicy(BaseModel):
    """Enforces fixed single-model execution with zero fallback models at the P6.2 boundary."""

    approved_model: str = Field(default=APPROVED_P6_2_MODEL)
    approved_provider: str = Field(default=APPROVED_P6_2_PROVIDER)
    max_completion_tokens: int = Field(default=1000, ge=1)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    def apply_and_verify(self, cfg: AppConfig | None) -> tuple[AppConfig, str]:
        """Validates config, enforces single-model & max_tokens cap, and returns (cfg, config_sha256)."""
        if cfg is None:
            raise SingleModelPolicyError("AppConfig is required for P6.2 single-model enforcement.")
        if cfg.generation.model != self.approved_model:
            raise SingleModelPolicyError(
                f"Unexpected generation model '{cfg.generation.model}'; expected '{self.approved_model}'."
            )
        if not cfg.generation.model.startswith(f"{self.approved_provider}/"):
            raise SingleModelPolicyError(
                f"Provider substitution rejected: '{cfg.generation.model}' is not '{self.approved_provider}/...'."
            )
        if cfg.generation.fallbacks.enabled or cfg.generation.fallbacks.models:
            raise SingleModelPolicyError(
                "Fallback models are prohibited in P6.2; config.generation.fallbacks must be disabled and empty."
            )

        safe_cfg = cfg.model_copy(deep=True)
        safe_cfg.generation.fallbacks.enabled = False
        safe_cfg.generation.fallbacks.models = []
        safe_cfg.generation.max_tokens = min(safe_cfg.generation.max_tokens, self.max_completion_tokens)

        payload = {
            "model": safe_cfg.generation.model,
            "fallbacks_enabled": safe_cfg.generation.fallbacks.enabled,
            "fallback_models": safe_cfg.generation.fallbacks.models,
            "temperature": safe_cfg.generation.temperature,
            "max_tokens": safe_cfg.generation.max_tokens,
        }
        cfg_sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return safe_cfg, cfg_sha


class AttemptTokenUsageRecord(BaseModel):
    """Attempt-scoped streaming token-usage record distinguishing provider-reported vs null."""

    attempt_id: str
    configured_provider: str = APPROVED_P6_2_PROVIDER
    configured_model: str = APPROVED_P6_2_MODEL
    effective_model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    usage_source: str  # "provider_reported" | "unavailable"
    provider_request_id: str | None = None
    stream_completed: bool = False
    stream_interrupted: bool = False
    error_detail: str | None = None
    estimated_input_tokens: int | None = None


class P62StreamingClientAdapter(StreamingLLMClientProtocol):
    """Captures provider-reported usage and effective model from LiteLLM-shaped stream chunks per attempt_id."""

    def __init__(
        self,
        chunk_stream_factory: Callable[[str, list[dict[str, str]], dict[str, Any]], AsyncIterator[Any]],
        attempt_id: str,
        approved_model: str = APPROVED_P6_2_MODEL,
        estimated_input_tokens: int | None = None,
    ) -> None:
        self.chunk_stream_factory = chunk_stream_factory
        self.attempt_id = attempt_id
        self.approved_model = approved_model
        self.captured_usage: AttemptTokenUsageRecord = AttemptTokenUsageRecord(
            attempt_id=attempt_id,
            configured_model=approved_model,
            usage_source="unavailable",
            estimated_input_tokens=estimated_input_tokens,
        )
        self._seen_chunk_ids: set[int] = set()
        self.last_stream_options: dict[str, Any] | None = None
        self.last_request_params: dict[str, Any] | None = None
        self.policy_error: SingleModelPolicyError | None = None

    async def stream_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1000,
        timeout_seconds: float = 30.0,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        if model != self.approved_model:
            raise SingleModelPolicyError(
                f"Blocked attempt to invoke unapproved model '{model}' (expected '{self.approved_model}')."
            )

        stream_options = kwargs.get("stream_options") or {"include_usage": True}
        self.last_stream_options = stream_options
        self.last_request_params = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout_seconds": timeout_seconds,
            "stream_options": stream_options,
        }
        raw_iter = self.chunk_stream_factory(model, messages, self.last_request_params)

        try:
            async for chunk in raw_iter:
                cid = id(chunk)
                if cid in self._seen_chunk_ids:
                    continue
                self._seen_chunk_ids.add(cid)

                req_id = getattr(chunk, "id", None) or (chunk.get("id") if isinstance(chunk, dict) else None)
                eff_model = getattr(chunk, "model", None) or (chunk.get("model") if isinstance(chunk, dict) else None)
                if eff_model and str(eff_model) != self.approved_model and f"{APPROVED_P6_2_PROVIDER}/{eff_model}" != self.approved_model:
                    raise SingleModelPolicyError(
                        f"Effective model mismatch detected in provider stream: '{eff_model}' != '{self.approved_model}'."
                    )

                usage = getattr(chunk, "usage", None) if not isinstance(chunk, dict) else chunk.get("usage")
                if usage is not None:
                    p_tok = getattr(usage, "prompt_tokens", None) if not isinstance(usage, dict) else usage.get("prompt_tokens")
                    c_tok = getattr(usage, "completion_tokens", None) if not isinstance(usage, dict) else usage.get("completion_tokens")
                    t_tok = getattr(usage, "total_tokens", None) if not isinstance(usage, dict) else usage.get("total_tokens")
                    self.captured_usage = self.captured_usage.model_copy(
                        update={
                            "effective_model": str(eff_model) if eff_model else self.captured_usage.effective_model,
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                            "total_tokens": t_tok,
                            "usage_source": "provider_reported" if (p_tok is not None or c_tok is not None or t_tok is not None) else "unavailable",
                            "provider_request_id": str(req_id) if req_id else self.captured_usage.provider_request_id,
                        }
                    )
                elif eff_model or req_id:
                    self.captured_usage = self.captured_usage.model_copy(
                        update={
                            "effective_model": str(eff_model) if eff_model else self.captured_usage.effective_model,
                            "provider_request_id": str(req_id) if req_id else self.captured_usage.provider_request_id,
                        }
                    )

                choices = getattr(chunk, "choices", None) if not isinstance(chunk, dict) else chunk.get("choices")
                if choices:
                    c0 = choices[0]
                    delta = getattr(c0, "delta", None) if not isinstance(c0, dict) else c0.get("delta")
                    if delta is not None:
                        content = getattr(delta, "content", None) if not isinstance(delta, dict) else delta.get("content")
                        if content:
                            yield str(content)

            self.captured_usage = self.captured_usage.model_copy(update={"stream_completed": True})
        except Exception as exc:
            if isinstance(exc, SingleModelPolicyError):
                self.policy_error = exc
            had_partial = (
                self.captured_usage.prompt_tokens is not None
                or self.captured_usage.completion_tokens is not None
                or self.captured_usage.total_tokens is not None
            )
            self.captured_usage = self.captured_usage.model_copy(
                update={
                    "usage_source": "partial" if had_partial else "unavailable",
                    "stream_completed": False,
                    "stream_interrupted": True,
                    "error_detail": f"{type(exc).__name__}: {exc}",
                }
            )
            raise


def default_live_litellm_chunk_stream_factory(
    client: DefaultLiteLLMStreamingClient | None = None,
) -> Callable[[str, list[dict[str, str]], dict[str, Any]], AsyncIterator[Any]]:
    """Returns a P6.2 live chunk-stream factory backed by DefaultLiteLLMStreamingClient."""
    litellm_client = client or DefaultLiteLLMStreamingClient()

    async def _factory(
        model: str,
        messages: list[dict[str, str]],
        params: dict[str, Any],
    ) -> AsyncIterator[Any]:
        async for chunk in litellm_client.stream_raw_chunks(
            model=model,
            messages=messages,
            temperature=float(params.get("temperature", 0.1)),
            max_tokens=int(params.get("max_tokens", 1000)),
            timeout_seconds=float(params.get("timeout_seconds", 30.0)),
            stream_options=params.get("stream_options", {"include_usage": True}),
        ):
            yield chunk

    return _factory
