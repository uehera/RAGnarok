"""
FastAPI Application Factory for RAGnarok.

Serves RESTful APIs, SSE event streams, and static single-page interface.
"""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ragnarok.api.routes import router
from ragnarok.core.config import load_config
from ragnarok.storage.database import close_all_pools


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manages shared DuckDB pool lifecycle and non-blocking model warmup."""
    import os

    if os.environ.get("RAGNAROK_FORBID_PROD_DB") != "1":
        try:
            from ragnarok.core.config import resolve_repo_path
            from ragnarok.evidence import EvidenceRegistry
            from ragnarok.storage.database import get_db_pool

            cfg = load_config()
            pool = get_db_pool(db_path=str(resolve_repo_path(cfg.secrets.db_path)))
            EvidenceRegistry(pool).ensure_schema()

            from ragnarok.indexing.reindexer import sync_indexes_if_needed

            sync_indexes_if_needed(pool, cfg)
        except Exception as exc:
            import structlog

            structlog.get_logger(__name__).warning(
                "Startup DuckDB/index sync check failed", error=str(exc)
            )

    from ragnarok.retrieval.pipeline import start_background_warmup

    start_background_warmup()

    yield
    close_all_pools()


def create_app() -> FastAPI:
    """Creates and configures the FastAPI application instance."""
    config = load_config()
    app = FastAPI(
        title="RAGnarok API",
        description="Security-Aware Context Screening & Evidence Selection for RAG Systems",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    allowed_origins = (
        ["*"] if config.general.environment == "development" else config.api.cors_allow_origins
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials="*" not in allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        """Return structured JSON errors without leaking internal tracebacks."""
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "error_type": type(exc).__name__,
                "path": request.url.path,
            },
        )

    @app.middleware("http")
    async def enforce_optional_api_key(request: Request, call_next):
        if (
            config.api.require_auth
            and config.secrets.ragnarok_api_key is not None
            and request.url.path.startswith("/api/")
        ):
            expected = config.secrets.ragnarok_api_key.get_secret_value()
            provided = request.headers.get("X-API-Key") or ""
            auth_header = request.headers.get("Authorization") or ""
            if auth_header.startswith("Bearer "):
                provided = auth_header[len("Bearer ") :].strip()
            if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
                return JSONResponse(
                    status_code=401, content={"detail": "Invalid or missing API key"}
                )
        return await call_next(request)

    @app.middleware("http")
    async def add_no_cache_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
            "font-src 'self' data:; connect-src 'self'",
        )
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    app.include_router(router)

    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        index_file = static_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {
            "status": "online",
            "message": "RAGnarok API is active. Open /docs for Swagger interactive documentation.",
        }

    return app


# Root application instance for uvicorn
app = create_app()
