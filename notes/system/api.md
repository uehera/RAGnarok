# FastAPI REST & SSE Streaming API (`src/ragnarok/api/`)

RAGnarok exposes a **FastAPI** backend (`app.py`, `routes.py` aggregator, and modular sub-routers under `src/ragnarok/api/routers/`) serving REST endpoints, Server-Sent Events (SSE) chat streaming, and the air-gapped single-page Web UI (`static/`).

> [!NOTE]
> **RAES Decision:** With `raes.locked = true` and `raes.enabled = false` in `config.toml`, API endpoints run **4-Way Guardrails + Tantivy + USearch INT8** by default without triggering frozen `RAES-OPT` research codepaths.

---

## 1. Sub-Router Topology & Lifecycle

| Module | Responsibility |
|---|---|
| `api/app.py` | FastAPI lifespan (DuckDB pool init, `sync_indexes_if_needed()`, non-blocking model warmup), optional API-key auth, static SPA mount. |
| `api/routes.py` | Thin `/api` router aggregator preserving backward-compatible re-exports. |
| `api/routers/shared.py` | `QueryRequest` schema, `_get_shared_guardrails()`, bounded upload helper (`_MAX_UPLOAD_BYTES = 50 MiB`). |
| `api/routers/health.py` | `/api/health`, `/api/warmup`, `/api/ready`, `/api/stats`. |
| `api/routers/chat.py` | `/api/query` (sync) and `/api/chat/stream` (SSE). |
| `api/routers/documents.py` | `/api/documents`, `/api/library`, `/api/ingest`, `/api/ingest/batch`, `/api/reindex`, `/api/quarantine`. |
| `api/routers/metrics.py` | `/api/metrics`, `/api/metrics/report`, `/api/benchmarks`, `/api/benchmarks/report`. |

- **Optional API Key Auth:** When `api.require_auth = true` and `RAGNAROK_API_KEY` is set, `/api/*` requests require `X-API-Key` or `Authorization: Bearer <token>` (verified with `hmac.compare_digest`).

---

## 2. Endpoint Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Serves the air-gapped Web UI (`index.html`). |
| `/api/health` | `GET` | Liveness probe (`{"status": "ok", ...}`). |
| `/api/ready` | `GET` | Readiness probe checking DuckDB, indexes, and optional RAES readiness. |
| `/api/warmup` | `GET` | Returns background model warmup progress, `indexing_backend`, `active_model`, and `raes_enabled`. |
| `/api/stats` | `GET` | Document/chunk counts, quarantine count, active engines (`Tantivy` / `USearch I8`), and DB lock warnings. |
| `/api/metrics` | `GET` | Live operational telemetry snapshot (request outcomes, stage latencies, recent events, corpus/index health). |
| `/api/metrics/report` | `GET` | Downloadable Markdown operational telemetry report. |
| `/api/ingest` | `POST` | Multipart single-file upload (`50 MiB` cap, path-traversal-safe) with Document Guard + incremental indexing. |
| `/api/ingest/batch` | `POST` | Multi-file upload with single batch reindex. |
| `/api/reindex` | `POST` | Rebuilds Tantivy & USearch INT8 indexes from DuckDB chunks. |
| `/api/documents` | `GET` | Lists indexed documents and chunk counts for the Library view. |
| `/api/documents/{document_id}` | `DELETE` | Deletes a document from DuckDB, Tantivy, and USearch INT8 incrementally. |
| `/api/library` | `DELETE` | Clears all documents, chunks, indexes, and quarantine artifacts. |
| `/api/quarantine` | `GET` | Lists quarantined adversarial documents and forensic threat metadata. |
| `/api/query` | `POST` | Synchronous guarded query returning answer, citations, evidence, receipt, and latencies. |
| `/api/chat/stream` | `POST` | SSE streaming endpoint emitting `meta`, `token`, `refusal`, `error`, and `done` events. |
