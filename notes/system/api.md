# FastAPI REST & SSE Streaming API (`src/ragnarok/api/`)

RAGnarok exposes a **FastAPI** backend (`app.py`, `routes.py`) serving REST endpoints, Server-Sent Events (SSE) chat streaming, and the air-gapped single-page Web UI (`static/`).

---

## 1. Startup Lifecycle & Auth

- **Lifespan (`app.py`):** When `RAGNAROK_FORBID_PROD_DB != "1"`, initializes the DuckDB pool, ensures `EvidenceRegistry` schema, runs **`sync_indexes_if_needed()`** (auto-reindexing Tantivy & USearch INT8 if out of sync with DuckDB), and starts non-blocking background model warmup.
- **Optional API Key Auth:** When `api.require_auth = true` and `RAGNAROK_API_KEY` is set, `/api/*` requests require `X-API-Key` or `Authorization: Bearer <token>` (verified with `hmac.compare_digest`).

---

## 2. Endpoint Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Serves the air-gapped Web UI (`index.html`). |
| `/api/health` | `GET` | Liveness probe (`{"status": "ok", ...}`). |
| `/api/ready` | `GET` | Readiness probe checking DuckDB, Tantivy/USearch (or legacy) indexes, and RAES readiness. |
| `/api/warmup` | `GET` | Returns background model warmup progress, `indexing_backend`, and `raes_enabled`. |
| `/api/stats` | `GET` | Document/chunk counts, quarantine count, active engines (`Tantivy` / `USearch I8` or `BM25s` / `TurboVec`), and DB lock warnings. |
| `/api/metrics` | `GET` | Operational telemetry snapshot (request outcomes, stage latencies, sanitized recent events, corpus/index health). |
| `/api/metrics/report` | `GET` | Downloadable JSON operational report. |
| `/api/ingest` | `POST` | Multipart single-file upload (`_MAX_UPLOAD_BYTES = 50 MiB`, path-traversal-safe) with Document Guard + incremental indexing. |
| `/api/ingest/batch` | `POST` | Multi-file upload with single batch reindex. |
| `/api/reindex` | `POST` | Rebuilds Tantivy & USearch INT8 (or legacy) indexes from DuckDB chunks. |
| `/api/documents` | `GET` | Lists indexed documents and metadata for the Library view. |
| `/api/documents/{document_id}` | `DELETE` | Deletes a document from DuckDB, Tantivy, and USearch INT8 incrementally. |
| `/api/vault` | `GET` | Lists quarantined adversarial documents and forensic threat records. |
| `/api/query` | `POST` | Synchronous guarded query returning answer, citations, evidence, receipt, and latencies. |
| `/api/chat/stream` | `POST` | SSE streaming endpoint emitting `meta`, `token`, `refusal`, `error`, and `done` events. |
