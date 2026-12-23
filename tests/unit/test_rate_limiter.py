"""Unit tests for client-side ModelRateLimiter and fallback rate-limit backoff."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta

import pytest

from ragnarok.core.config import load_config
from ragnarok.generation.fallback import stream_with_fallback
from ragnarok.generation.rate_limiter import (
    ModelQuota,
    ModelRateLimiter,
    RateLimitQuotaExhaustedError,
)


def test_rate_limiter_enforces_rpm_and_rpd() -> None:
    now = [100.0]
    today = [date(2026, 12, 22)]

    limiter = ModelRateLimiter(
        quotas={"m1": ModelQuota(rpm=2, rpd=3)},
        max_wait_seconds=0.0,
        clock=lambda: now[0],
        date_fn=lambda: today[0],
    )

    asyncio.run(limiter.acquire("m1"))
    asyncio.run(limiter.acquire("m1"))

    # Third request within 60s exceeds RPM=2 and max_wait_seconds=0.0
    with pytest.raises(RateLimitQuotaExhaustedError, match="RPM limit"):
        asyncio.run(limiter.acquire("m1"))

    # Advance past 60s window -> 3rd request succeeds (reaches RPD=3)
    now[0] += 61.0
    asyncio.run(limiter.acquire("m1"))

    # Advance another 61s -> RPM ok, but RPD=3 exhausted
    now[0] += 61.0
    with pytest.raises(RateLimitQuotaExhaustedError, match="Daily RPD limit"):
        asyncio.run(limiter.acquire("m1"))

    # Next UTC day resets RPD counter
    today[0] = today[0] + timedelta(days=1)
    asyncio.run(limiter.acquire("m1"))


def test_stream_with_fallback_skips_exhausted_primary_and_retries_429() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.primary_429_once = True

        async def stream_completion(self, model: str, **kwargs):
            self.calls.append(model)
            if model == "primary" and self.primary_429_once:
                self.primary_429_once = False
                raise RuntimeError("429 Too Many Requests")
            yield "ok"

    client = FakeClient()
    limiter = ModelRateLimiter(
        quotas={"primary": ModelQuota(rpm=15, rpd=500), "fallback": ModelQuota(rpm=10, rpd=20)},
        max_wait_seconds=0.0,
    )

    async def _run():
        stream, model_used, fallback_triggered = await stream_with_fallback(
            models=["primary", "fallback"],
            messages=[{"role": "user", "content": "hi"}],
            client=client,
            rate_limiter=limiter,
            retry_on_429=1,
        )
        tokens = [t async for t in stream]
        return tokens, model_used, fallback_triggered

    tokens, model_used, fallback_triggered = asyncio.run(_run())
    assert tokens == ["ok"]
    assert model_used == "primary"
    assert fallback_triggered is False
    assert client.calls == ["primary", "primary"]


def test_config_loads_gemini_rate_limits() -> None:
    cfg = load_config()
    rl = cfg.generation.rate_limits
    assert rl.enabled is True
    assert rl.models["gemini/gemini-3.1-flash-lite-preview"].rpm == 15
    assert rl.models["gemini/gemini-3.1-flash-lite-preview"].rpd == 500
    assert rl.models["gemini/gemini-2.5-flash-lite"].rpm == 10
    assert rl.models["gemini/gemini-2.5-flash-lite"].rpd == 20
