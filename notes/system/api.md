# FastAPI Web API & Security Specification

RAGnarok exposes a typed **FastAPI** service (`src/ragnarok/api/app.py`, `src/ragnarok/api/routes.py`) serving REST endpoints, Server-Sent Events (SSE) token streams, interactive OpenAPI/Swagger documentation (`/docs`, `/redoc`), and the air-gapped single-page Web UI (`/`).

---

## 1. Application Factory, Middleware & Security Controls (`app.py`)

`create_app()` configures lifecycle, authentication, CORS, caching, and response hardening:

| Control | Implementation | Purpose |
|---|---|---|
| **Lifespan Pool Management** | `@asynccontextmanager lifespan` calls `close_all_pools()` on shutdown | Cleanly closes shared DuckDB connections on server exit. |
| **Optional API Key Auth** | `enforce_optional_api_key` middleware (`config.api.require_auth` + `RAGNAROK_API_KEY`) | Validates `X-API-Key` or `Authorization: Bearer <token>` on `/api/*` using constant-time `hmac.compare_digest()`. |
| **CORS Policy** | `CORSMiddleware` | Uses `["*"]` in `development` (`allow_credentials=False` when wildcard is active) or explicit `cors_allow_origins` in production. |
| **Security Headers** | HTTP middleware on all responses | Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: strict-origin-when-cross-origin`. |
| **Static Asset Cache Control** | Applied to `/` and `/static/*` | Sets `Cache-Control: no-cache, no-store, must-revalidate, max-age=0` so UI updates take effect immediately. |

---

## 2. Complete Endpoint Reference (`routes.py`)

| Method & Path | Request / Parameters | Response | Description |
|---|---|---|---|
| `GET /` | — | `text/html` | Serves the single-page Web UI (`static/index.html`). |
| `GET /docs`, `GET /redoc` | — | HTML | Interactive OpenAPI Swagger UI and ReDoc documentation. |
| `GET /api/health` | — | `{"status": "ok", "service": "ragnarok-api", "version": "1.0.0"}` | Lightweight liveness probe with zero disk or DuckDB I/O. |
| `GET /api/stats` | — | JSON telemetry | Document count, chunk count, quarantine count, BM25s/TurboVec readiness, and DuckDB lock warning if another process holds the file lock. |
| `POST /api/query` | `QueryRequest` (JSON) | JSON (`answer`, `citations`, `evidence`, `raes_telemetry`, `retrieval_metrics`) | Synchronous guardrail check → retrieval → RAES → `UniversalGenerationGateway` synthesis. |
| `POST /api/chat/stream` | `QueryRequest` (JSON) | `text/event-stream` (SSE) | Streams status events, tokens (`SpeculativeStreamSanitizer`), citations, evidence cards, and `[DONE]`. |
| `GET /api/documents` | — | `list[dict]` | Lists all ingested documents in DuckDB with chunk counts, file types, sizes, and status. |
| `POST /api/ingest` | `file: UploadFile` (`multipart/form-data`) | JSON (`status`, `filename`, `indexed_chunks`) | Bounded (`50 MiB`) upload, SHA-256 deduplication, quarantine screening, and incremental index sync. |
| `POST /api/ingest/batch` | `files: list[UploadFile]` (`multipart/form-data`) | JSON (`processed`, `indexed_chunks`, `results`) | Bounded multi-file upload with single batch reindex and temporary upload cleanup. |
| `POST /api/reindex` | — | JSON (`status`, `indexed_chunks`) | Rebuilds BM25s and TurboVec indexes directly from DuckDB child chunks. |
| `GET /api/quarantine` | — | `list[dict]` | Lists forensic quarantine JSON sidecars from `data/quarantine/` sorted newest first. |
| `GET /api/metrics` | — | JSON telemetry | Returns live process operational telemetry, RAES-OPT readiness (`config_sha256`), DuckDB corpus health, stage latency distributions (`None`/`N/A` when unobserved), and canonical metric catalog. |
| `GET /api/metrics/report` | — | `text/markdown` download | Generates and downloads a factual Markdown operational telemetry report from live runtime state. |
| `GET /api/benchmarks` | — | JSON telemetry (deprecated) | Deprecated compatibility alias for `/api/metrics` (zero fabricated or historical benchmark data). |
| `GET /api/benchmarks/report` | — | `text/markdown` download | Deprecated compatibility alias for `/api/metrics/report`. |

---

## 3. Request Validation & Bounded Upload Safety

### 3.1 `QueryRequest` Schema Bounds
Every `/api/query` and `/api/chat/stream` payload is validated by Pydantic v2 before reaching retrieval or generation:

| Field | Type & Constraint | Default | Validation Behavior |
|---|---|---|---|
| `query` | `str` (`min_length=1`, non-whitespace) | Required | Blank or whitespace-only queries return HTTP `422`. |
| `strategy` | `Literal["hybrid", "dense", "bm25", "lexical"]` | `"hybrid"` | Unknown strategy strings return HTTP `422`. |
| `rerank` | `bool` | `true` | Toggles FlashRank cross-encoder reranking. |
| `self_rag` | `bool` | `false` | Enables Self-RAG `DIRECT_GENERATE` routing. |
| `multi_hop` | `bool` | `false` | Enables two-hop clause & entity-bridge retrieval. |
| `budget` | `int` (`ge=1, le=32000`) | `4000` | Out-of-range budgets return HTTP `422`. |
| `history` | `list[dict[str, str]]` (`max_length=50`) | `[]` | Bounds multi-turn conversation history payload size. |

### 3.2 Bounded Multipart Uploads (`_save_upload_bounded`)
Both `/api/ingest` and `/api/ingest/batch` stream uploaded bytes in `64 KiB` chunks through `_save_upload_bounded()`:
- Normalizes filenames via `Path(filename).name` to prevent path-traversal (`../`) writes outside `data/uploads/`.
- Enforces `_MAX_UPLOAD_BYTES = 50 MiB`; oversized payloads immediately unlink partial files and return **HTTP `413 Payload Too Large`**.

---

## 4. Error Handling & HTTP Status Semantics

```mermaid
flowchart LR
    REQ["HTTP /api/* Request"] --> AUTH{"API Key Valid?<br>(when require_auth=true)"}
    AUTH -- "No" --> E401["401 Unauthorized"]
    AUTH -- "Yes" --> VAL{"Pydantic / Upload<br>Validation"}
    VAL -- "Invalid Query" --> E422["422 Unprocessable Entity"]
    VAL -- "File > 50 MiB" --> E413["413 Payload Too Large"]
    VAL -- "Valid" --> EXEC["Guardrails -> RAES -> Gateway"]

    EXEC -- "RAES Unavailable / Blocked" --> E503["503 Service Unavailable<br>(Sanitized Code)"]
    EXEC -- "Gateway Security Violation" --> E403["403 Forbidden<br>(Sanitized Code)"]
    EXEC -- "Upstream LLM Outage" --> E502["502 Bad Gateway"]
    EXEC -- "Success" --> E200["200 OK (JSON or SSE)"]
```

- **Sanitized Error Responses:** `RaesEnforcementError` and `GatewaySecurityViolation` pass through `sanitize_error_code_and_message()` so internal stack traces or database paths are never leaked to API clients.
- **Process-Local Operational Telemetry:** `OperationalMetricsStore` (`src/ragnarok/core/telemetry.py`) records process-local, thread-safe request lifecycle counts (`received`, `in_progress`, and mutually exclusive `terminal_outcomes`: `completed`, `input_guard_rejected`, `raes_rejected`, `gateway_rejected`, `provider_failed`, `cancelled`, `internal_failed`), independent secondary flags (`empty_context_abstained`, `model_abstained`, `withheld`, `pii_redacted`, `fallback_unverified`), RAES-OPT decisions, gateway verification outcomes, and rolling-window (`500` samples) stage latency percentiles (`p50`/`p95`/`mean`, returning `None` -> `N/A` when unobserved). Independent CLI processes do not share counters with the API server.
