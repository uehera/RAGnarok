"""
Deterministic Serialization, Sorting, and ID Helpers (Mission B2).

Provides canonical JSON encoding, stable deterministic sorting, and
reproducible UUID5 generation for experiment infrastructure.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

_RAGNAROK_EXPERIMENT_NAMESPACE = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def _normalize_for_json(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, set):
        return sorted((_normalize_for_json(v) for v in value), key=lambda x: str(x))
    if isinstance(value, tuple):
        return [_normalize_for_json(v) for v in value]
    if isinstance(value, list):
        return [_normalize_for_json(v) for v in value]
    if isinstance(value, dict):
        return {
            str(k): _normalize_for_json(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    return value


def canonical_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize any JSON-compatible structure deterministically with sorted keys."""
    normalized = _normalize_for_json(obj)
    return json.dumps(
        normalized,
        sort_keys=True,
        indent=indent,
        separators=(",", ":") if indent is None else None,
        allow_nan=False,
    )


def deterministic_sort[T](
    items: Iterable[T],
    *,
    key: Callable[[T], Any],
    tie_breaker: Callable[[T], Any] | None = None,
    reverse: bool = False,
) -> list[T]:
    """Perform a stable sort with an explicit deterministic tie-breaker."""
    materialized = list(items)
    if tie_breaker is not None:
        materialized.sort(key=tie_breaker)
    materialized.sort(key=key, reverse=reverse)
    return materialized


def deterministic_uuid(scope: str, name: str) -> UUID:
    """Generate a reproducible UUID5 from scope and name."""
    return uuid5(_RAGNAROK_EXPERIMENT_NAMESPACE, f"{scope}:{name}")
