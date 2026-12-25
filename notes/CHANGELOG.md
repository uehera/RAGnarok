# RAGnarok Changelog

## [v1.2-opt] - 2026-12-25 - Architecture Hardening, RAES Lock & System Benchmarks

### Added
- **RAES Runtime Lock:** Added `raes.locked = true` in `config.toml` and `src/ragnarok/core/config.py` so `load_config()` blocks accidental RAES-OPT activation in production while keeping frozen `RAES-OPT` intact.
- **Modular API & CLI Packages:** Split `src/ragnarok/api/routes.py` into `src/ragnarok/api/routers/` (`shared`, `health`, `chat`, `documents`, `metrics`) and `src/ragnarok/cli/main.py` into `src/ragnarok/cli/commands/` (`interactive`, `query_chat`, `corpus`, `diagnostics`), preserving existing imports and aliases.
- **RAGnarok System Benchmark Suite:** Added `benchmarks/ragnarok_system/` evaluating 20 documents (including 10 distractors), 25 retrieval queries, 4-Way Guardrails TPR/FPR/F1, CPU latency/footprint, deterministic grounding, and optional `--live-e2e` evaluation.

### Changed
- **RAES-Free Default Identity:** Replaced residual `"RAES"` labels in `rag ui` (`app.js`) and `rag chat` (`repl.py`) with `4-Way Guardrails · SHA-256 Evidence Receipt` when `raes.enabled = false`.
- **Production Index Checks:** Updated `src/ragnarok/core/diagnostics.py` (`rag doctor`) to verify `tantivy` and `usearch` imports and `data/indexes/{tantivy,usearch}/` paths.

### Fixed
- **Guardrail Precision & Recall:** Added quoted educational-example masking in `src/ragnarok/guardrails/document_guard.py` (`0.00%` FPR on security docs) and Tier-1 jailbreak/override rules in `src/ragnarok/guardrails/input_guard.py` (`83.33%` sync TPR).
- **Code Hygiene & Safety:** Fixed missing imports in `reindexer.py` and resolved `ruff`/`ty` diagnostics across `pipeline.py` and `guardrails/`.

### Removed
- Excluded legacy `bm25/` and `dense/` index directories from active production initialization and `rag doctor` checks.

---

## [v1.1-opt] - 2026-12-23 - Local-Production Migration & 4-Way Guardrails

### Added
- **Incremental Indexing:** Added `TantivyLexicalIndex` and `USearchDenseIndex` (INT8 quantized HNSW) with `sync_indexes_if_needed()` startup consistency checks in `src/ragnarok/indexing/reindexer.py`.
- **Expanded Ingestion:** Added `.docx`, `.csv`, `.json`, `.html`, and source code parsers in `src/ragnarok/ingestion/parser.py`.
- **4-Way Guardrails Upgrades:** Added educational query escalation, DuckDB `chunk_sha256` clean-chunk cache, surgical line-level context de-fanging, streaming `CANARY-<hex>` tripwire, `verify_numeric_citation_integrity()`, and SHA-256 provenance receipts.
- **Retrieval, Generation & UX:** Added document filename filtering, weighted RRF, `0ms` instant conversational replies, rate-limit pacing, optional Ollama fallback readiness, ghost-citation stripping, and `DELETE /api/documents/{document_id}`.

### Changed
- Set default runtime to Fast Mode (`raes.enabled = false`, `indexing.backend = "tantivy_usearch"`) while keeping `legacy` (`BM25s + TurboVec`) routing when `raes.enabled = true`.
- Simplified Metrics UI (`Overview`, `Security`, `Recent Activity`), refreshed CLI shells, and updated `README.md`, `.gitignore`, and `notes/`.

### Fixed
- Aligned `ReindexService` with `pipeline.py` backend routing, fixed `Path(resolve_repo_path(...))` handling, and fixed multi-turn educational query false positives.

### Removed
- Removed `notes/artifacts/`, stale `BM25s`/`TurboVec` Fast Mode labels, and `google-chrome-stable_current_amd64.deb` from the repo root.

---

## Production Hardening - 2026-12-20 - UI Refinement, Streaming & Readiness

### Added
- Added `/api/ready` readiness probe, structured `500` JSON exception handling, `rag-chat` / `rag-ui` / `rag-dev` CLI entrypoints, and non-blocking startup model warmup in `api/app.py`.
- Added standardized sanitized error codes, single primary error cards (`Retry` + `View details`) in `app.js`, and real-time token streaming via `SpeculativeStreamSanitizer`.

### Changed
- Aligned `[guardrails]` with `leolee99/PIGuard`, separated `retrieval_ms` from `raes_context_ms`, and updated `notes/research/` and `notes/system/raes.md` to reflect verified freeze status.

### Fixed
- Stabilized `pytest` suite (`extractors.py`, gateway tests, browser E2E) and replaced stuck `"Measuring..."` / `"Searching..."` UI states with `"Not measured"` / `"Insufficient data"`.

---

## Phase 5.5 - 2026-12-18 - Health Inspection & Telemetry Closure

### Added
- Added `inspect_corpus_and_index_health()` in `src/ragnarok/storage/database.py` so missing, locked, or invalid DBs report `None`/`N/A` instead of `0`.
- Added strict SHA-256 manifest validation and 10 regression tests in `RAGnarok-Research/`.

### Changed
- Upgraded `OperationalMetricsStore` (`core/telemetry.py`), `/api/query`, and `/api/chat/stream` to track `received`, `in_progress`, `terminal_outcomes`, cancellation, and abstention types.

---

## Phase 5 - 2026-12-17 - Operational Telemetry & Dashboard Sync

### Added
- Added thread-safe `OperationalMetricsStore`, canonical metric catalog, `GET /api/metrics`, and `GET /api/metrics/report`.

### Changed
- Synced `index.html` and `app.js` with the Operational Telemetry dashboard and converted `/api/benchmarks` into a compatibility alias for `/api/metrics`.

---

## Phase 4 - 2026-12-17 - Frozen RAES-OPT Integration

### Added
- Added `check_raes_opt_readiness()` (`src/ragnarok/raes/raes_opt_config.py`) and wired `get_shared_raes_opt_components()` into `src/ragnarok/retrieval/pipeline.py`.

### Fixed
- Fixed `effective_query` binding in `src/ragnarok/cli/main.py` and verified `48/48` integration tests.

---

## Phase 3 - 2026-12-17 - Repository Restructuring & Docs Unification

### Changed
- Separated private research workspaces into `RAGnarok-Research/` and `dev/`, and centralized maintained application documentation under `notes/`.
