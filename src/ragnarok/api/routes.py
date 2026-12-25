"""
FastAPI Route Aggregator for RAGnarok Web API.

Composes focused sub-routers under `ragnarok.api.routers`:
- `health`: /health, /warmup, /ready, /stats
- `chat`: /query, /chat/stream
- `documents`: /documents, /library, /reindex, /ingest, /ingest/batch, /quarantine
- `metrics`: /metrics, /metrics/report, /benchmarks, /benchmarks/report

Patchable dependencies and shared schemas remain exposed on this module for
backward compatibility with existing integrations and tests.
"""

from __future__ import annotations

from fastapi import APIRouter

from ragnarok.api.routers import chat, documents, health, metrics
from ragnarok.api.routers.chat import chat_stream, execute_query_sync
from ragnarok.api.routers.documents import (
    clear_library,
    delete_document_by_id,
    list_documents,
    list_quarantine_incidents,
    trigger_reindex,
    upload_and_ingest,
    upload_and_ingest_batch,
)
from ragnarok.api.routers.health import get_health, get_ready, get_stats, get_warmup
from ragnarok.api.routers.metrics import (
    download_benchmark_report,
    download_metrics_report,
    get_benchmarks,
    get_metrics,
)
from ragnarok.api.routers.shared import (
    _GUARDRAILS_CACHE,
    _MAX_UPLOAD_BYTES,
    QueryRequest,
    _get_shared_guardrails,
    _save_upload_bounded,
)
from ragnarok.core.config import load_config, resolve_repo_path
from ragnarok.gateway import UniversalGenerationGateway
from ragnarok.generation.fallback import stream_with_fallback
from ragnarok.guardrails import GuardrailsService
from ragnarok.ingestion.pipeline import IngestionPipeline
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
from ragnarok.retrieval.self_rag import SelfRagGate
from ragnarok.storage.database import get_db_pool, inspect_corpus_and_index_health

router = APIRouter(prefix="/api")
router.include_router(health.router)
router.include_router(chat.router)
router.include_router(documents.router)
router.include_router(metrics.router)

__all__ = [
    "_GUARDRAILS_CACHE",
    "_MAX_UPLOAD_BYTES",
    "GuardrailsService",
    "IngestionPipeline",
    "QueryRequest",
    "SelfRagGate",
    "UniversalGenerationGateway",
    "_get_shared_guardrails",
    "_save_upload_bounded",
    "chat_stream",
    "clear_library",
    "delete_document_by_id",
    "download_benchmark_report",
    "download_metrics_report",
    "execute_query_sync",
    "get_benchmarks",
    "get_db_pool",
    "get_health",
    "get_metrics",
    "get_ready",
    "get_stats",
    "get_warmup",
    "inspect_corpus_and_index_health",
    "list_documents",
    "list_quarantine_incidents",
    "load_config",
    "resolve_repo_path",
    "retrieve_and_assemble_context",
    "router",
    "stream_with_fallback",
    "trigger_reindex",
    "upload_and_ingest",
    "upload_and_ingest_batch",
]
