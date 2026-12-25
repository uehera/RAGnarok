"""Shared FastAPI API schemas, upload helpers, and guardrail service cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator

from ragnarok.guardrails import GuardrailsService

_GUARDRAILS_CACHE: dict[str, GuardrailsService] = {}
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB upload safety cap


def _get_shared_guardrails(config: Any) -> GuardrailsService:
    """Reuse GuardrailsService per serialized guardrails config within the process."""
    key = config.guardrails.model_dump_json()
    svc = _GUARDRAILS_CACHE.get(key)
    if svc is None:
        svc = GuardrailsService.from_config(config=config)
        _GUARDRAILS_CACHE[key] = svc
    return svc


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
    import ragnarok.api.routes as _routes

    limit = _routes._MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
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
