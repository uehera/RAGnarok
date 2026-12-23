"""
Client-side per-model RPM/RPD rate limiter for LLM generation requests.

Prevents burst traffic from immediately spilling onto low-RPD fallback models
by pacing requests within configured RPM windows and respecting daily RPD caps.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any


@dataclass(frozen=True)
class ModelQuota:
    """Per-model request rate limits."""

    rpm: int | None = None
    rpd: int | None = None


class RateLimitQuotaExhaustedError(RuntimeError):
    """Raised when a model's local RPM wait budget or daily RPD quota is exhausted."""


class ModelRateLimiter:
    """Thread-safe sliding-window RPM and UTC-day RPD rate limiter."""

    def __init__(
        self,
        quotas: dict[str, ModelQuota] | None = None,
        *,
        max_wait_seconds: float = 5.0,
        clock: Any = time.monotonic,
        date_fn: Any = None,
    ) -> None:
        self._quotas: dict[str, ModelQuota] = dict(quotas or {})
        self._max_wait_seconds = max(0.0, float(max_wait_seconds))
        self._clock = clock
        self._date_fn = date_fn or (lambda: datetime.now(UTC).date())
        self._lock = threading.Lock()
        self._rpm_windows: dict[str, deque[float]] = {}
        self._rpd_counts: dict[str, tuple[date, int]] = {}

    def configure(
        self,
        quotas: dict[str, ModelQuota],
        *,
        max_wait_seconds: float | None = None,
    ) -> None:
        """Update configured model quotas without clearing active counters."""
        with self._lock:
            self._quotas = dict(quotas)
            if max_wait_seconds is not None:
                self._max_wait_seconds = max(0.0, float(max_wait_seconds))

    def _prune_rpm_locked(self, model: str, now: float) -> deque[float]:
        window = self._rpm_windows.setdefault(model, deque())
        cutoff = now - 60.0
        while window and window[0] <= cutoff:
            window.popleft()
        return window

    def _get_rpd_locked(self, model: str, today: date) -> int:
        recorded_date, count = self._rpd_counts.get(model, (today, 0))
        if recorded_date != today:
            self._rpd_counts[model] = (today, 0)
            return 0
        return count

    def _try_reserve_locked(self, model: str) -> tuple[bool, float, str | None]:
        quota = self._quotas.get(model)
        if quota is None:
            return True, 0.0, None

        now = float(self._clock())
        today = self._date_fn()
        rpd_used = self._get_rpd_locked(model, today)
        if quota.rpd is not None and rpd_used >= quota.rpd:
            return False, 0.0, f"Daily RPD limit ({quota.rpd}) reached for {model} (429)"

        window = self._prune_rpm_locked(model, now)
        if quota.rpm is not None and len(window) >= quota.rpm:
            wait_for = max(0.01, (window[0] + 60.0) - now)
            return False, wait_for, f"RPM limit ({quota.rpm}) reached for {model} (429)"

        window.append(now)
        self._rpd_counts[model] = (today, rpd_used + 1)
        return True, 0.0, None

    async def acquire(self, model: str) -> float:
        """
        Acquire a request slot for `model`, sleeping briefly if within `max_wait_seconds`.
        Returns total seconds waited, or raises RateLimitQuotaExhaustedError.
        """
        waited = 0.0
        while True:
            with self._lock:
                ok, wait_for, reason = self._try_reserve_locked(model)
            if ok:
                return waited
            if wait_for <= 0.0 or (waited + wait_for) > self._max_wait_seconds:
                raise RateLimitQuotaExhaustedError(reason or f"Rate limit exceeded for {model}")
            await asyncio.sleep(wait_for)
            waited += wait_for

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return current per-model RPM and RPD usage."""
        with self._lock:
            now = float(self._clock())
            today = self._date_fn()
            models = set(self._quotas) | set(self._rpm_windows) | set(self._rpd_counts)
            out: dict[str, dict[str, Any]] = {}
            for model in sorted(models):
                window = self._prune_rpm_locked(model, now)
                rpd_used = self._get_rpd_locked(model, today)
                quota = self._quotas.get(model)
                out[model] = {
                    "rpm_used": len(window),
                    "rpm_limit": quota.rpm if quota else None,
                    "rpd_used": rpd_used,
                    "rpd_limit": quota.rpd if quota else None,
                }
            return out


_SHARED_LIMITER_LOCK = threading.Lock()
_SHARED_LIMITER: ModelRateLimiter | None = None


def get_shared_rate_limiter_from_config() -> ModelRateLimiter | None:
    """Return process-shared ModelRateLimiter if generation.rate_limits.enabled is True."""
    from ragnarok.core.config import load_config

    cfg = load_config().generation.rate_limits
    if not cfg.enabled:
        return None
    quotas = {
        model_id: ModelQuota(rpm=entry.rpm, rpd=entry.rpd)
        for model_id, entry in cfg.models.items()
    }
    with _SHARED_LIMITER_LOCK:
        global _SHARED_LIMITER
        if _SHARED_LIMITER is None:
            _SHARED_LIMITER = ModelRateLimiter(
                quotas=quotas,
                max_wait_seconds=cfg.max_wait_seconds,
            )
        else:
            _SHARED_LIMITER.configure(quotas, max_wait_seconds=cfg.max_wait_seconds)
        return _SHARED_LIMITER
