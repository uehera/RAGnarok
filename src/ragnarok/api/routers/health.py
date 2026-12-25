"""Health, warmup, readiness, and repository stats routes."""

from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response

router = APIRouter()


@router.get("/health")
def get_health() -> dict[str, str]:
    """Lightweight liveness probe with zero disk or database I/O."""
    return {"status": "ok", "service": "ragnarok-api", "version": "1.0.0"}


@router.get("/warmup")
def get_warmup() -> dict[str, Any]:
    """Return non-blocking background model warmup status."""
    import ragnarok.api.routes as _routes
    from ragnarok.retrieval.pipeline import get_warmup_status

    cfg = _routes.load_config()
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
    import ragnarok.api.routes as _routes
    from ragnarok.raes.raes_opt_config import check_raes_opt_readiness

    config = _routes.load_config()
    health = _routes.inspect_corpus_and_index_health(
        db_path=_routes.resolve_repo_path(config.secrets.db_path),
        bm25_path=_routes.resolve_repo_path("data/indexes/bm25"),
        dense_path=_routes.resolve_repo_path("data/indexes/dense"),
        quarantine_path=_routes.resolve_repo_path(config.guardrails.quarantine_directory),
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
    import ragnarok.api.routes as _routes

    config = _routes.load_config()
    health = _routes.inspect_corpus_and_index_health(
        db_path=_routes.resolve_repo_path(config.secrets.db_path),
        bm25_path=_routes.resolve_repo_path("data/indexes/bm25"),
        dense_path=_routes.resolve_repo_path("data/indexes/dense"),
        quarantine_path=_routes.resolve_repo_path(config.guardrails.quarantine_directory),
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
