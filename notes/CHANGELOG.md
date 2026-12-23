# RAGnarok Changelog

## [v1.1.opt] — 2026-12-23 — Local-Production Migration, 4-Way Guardrails & Startup Sync

### Added
- **Incremental Indexing (`src/ragnarok/indexing/`):** Added `TantivyLexicalIndex` (Rust BM25 with `en_stem` and single-document deletion) and `USearchDenseIndex` (INT8 quantized HNSW cosine index with `vectors.keymap.json` and key deletion).
- **Automatic Startup Index Sync:** Added `sync_indexes_if_needed()` in `src/ragnarok/indexing/reindexer.py` (wired into `src/ragnarok/api/app.py` lifespan) to detect DuckDB ↔ Tantivy/USearch count or UUID mismatches and auto-reindex on startup.
- **Expanded Document Ingestion:** Added `.docx`, `.csv`, `.json`, `.html`, and source code parsers alongside `.pdf`, `.md`, and `.txt` (`src/ragnarok/ingestion/parser.py`).
- **4-Way Guardrails Hardening (Phase 1 & 2):**
  - Input Guard educational cybersecurity query escalation (`_should_escalate_educational_query`) and multi-turn split-payload detection (`_check_multiturn_split_injection`).
  - Context Guard DuckDB `chunk_sha256` clean-chunk cache (`003_raes_optimized_schema.sql`), dual-score poison spike detector, and surgical line-level de-fanging (`_surgically_defang_lines`).
  - Output Guard streaming session `CANARY-<hex>` tripwire, `verify_numeric_citation_integrity()`, and SHA-256 provenance receipts.
- **Retrieval, Generation & UX:** Added query-aware document filename filtering (`extract_document_filters`), weighted RRF (`infer_rrf_query_weights`), `0ms` instant conversational replies (`src/ragnarok/core/conversational.py`), rate-limit pacing (`src/ragnarok/generation/rate_limiter.py`), optional Ollama fallback readiness, multi-citation normalization, ghost-citation stripping, and Library single-document delete (`DELETE /api/documents/{document_id}`).
- **Curated Test Suite:** Added `tests/unit/test_curated_comprehensive_suite.py`, `test_tantivy_usearch_indexing.py`, `test_guardrails_hardening.py`, `test_parser_formats.py`, `test_rrf_and_context_opt.py`, and `test_duckdb_raes_schema_and_cache.py` (`302` unit + integration tests passing under `RAGNAROK_FORBID_PROD_DB=1`).

### Changed
- **Default Runtime Mode:** Switched default configuration to Fast Mode (`raes.enabled = false`, `indexing.backend = "tantivy_usearch"`) for `2–4s` interactive CPU latency while preserving frozen `RAES-OPT` (`8ae98f3`) via automatic `legacy` (`BM25s + TurboVec`) routing when `raes.enabled = true`.
- **UI & CLI Alignment:** Redesigned the Metrics UI (`Overview`, `Security`, `Recent Activity`), updated `rag ui` / `rag chat` / `rag dev` (`probes.py`, `visuals.py`, `main.py`, `dev_shell.py`), and refreshed `README.md`, `.gitignore`, and `notes/`.

### Fixed
- Aligned `ReindexService` (`reindex_all`, `reindex_document`, `delete_document_from_indexes`) with `pipeline.py` so `raes.enabled = true` consistently uses `legacy` indexes.
- Wrapped `resolve_repo_path(...)` in `Path(...)` in `src/ragnarok/retrieval/pipeline.py` to prevent `TypeError` when path resolvers return `str`.
- Fixed multi-turn false positive in `src/ragnarok/guardrails/input_guard.py` when an educational cybersecurity query follows a normal conversation turn.

### Removed
- Removed `notes/artifacts/` and stale `BM25s`/`TurboVec` labels in active Fast Mode UI and CLI surfaces; removed `google-chrome-stable_current_amd64.deb` bloat from repo root.

---

## Phase 3 — Repository Restructuring & Documentation Unification (2026-12-17)
- Separated private research artifacts and evaluation workspaces into `RAGnarok-Research/` and `dev/`.
- Centralized maintained application documentation under `notes/` with directory `index.md` navigation.

## Production Hardening & Interface Refinement (2026-12-20)
- Preserved frozen `RAES-OPT` (`8ae98f3`) exclusively (`RAES-OPT-Code` remains excluded); aligned `config.toml` `[guardrails]` with `leolee99/PIGuard` and `enable_grounding_check = true`.
- Hardened `FastAPI` (`api/app.py`, `api/routes.py`) with `/api/ready`, structured `500` JSON exception handling, and `DatabasePool` `Path | str` support.
- Registered `rag-chat`, `rag-ui`, and `rag-dev` script aliases in `pyproject.toml`, enhanced `/sources` RAES-OPT telemetry in `cli/repl.py`, and stabilized the `pytest` suite (`extractors.py`, gateway tests, browser E2E, and conditional guards on moved research-artifact tests).
- **RAG UI Quality Refinement:** Standardized sanitized error codes & recovery hints (`core/telemetry.py`, `api/routes.py`), replaced stuck `"Measuring..."` / `"Searching..."` placeholders and duplicate error text with a single primary error card (`Retry` + `View details`) in `app.js`, separated `retrieval_ms` from `raes_context_ms` in `retrieval_metrics`, added non-blocking `RAES-OPT` (`PIGuard` + `DeBERTa NLI`) startup warmup in `api/app.py`, cached `GuardrailsService` and enabled real-time token streaming via `SpeculativeStreamSanitizer` when `enable_grounding_check = false` (`config.toml` primary model `groq/openai/gpt-oss-20b`, `timeout_seconds = 10.0`), and refined Metrics UI `"Not measured"` / `"Insufficient data"` semantics.
- Updated `notes/research/` to a public high-level overview and documented verified production integration status in `notes/system/raes.md`.

## Phase 4 — Frozen RAES-OPT Production Integration (2026-12-17)
- Wired `get_shared_raes_opt_components()` and `build_raes_opt_pipeline(registry=...)` into `src/ragnarok/retrieval/pipeline.py`.
- Added `check_raes_opt_readiness()` in `src/ragnarok/raes/raes_opt_config.py` and fixed `effective_query` binding in `src/ragnarok/cli/main.py`.
- Verified end-to-end production integration, fail-closed dependency handling, concurrent query isolation, and fixture equivalence (`48/48` tests passed).

## Phase 5.5 — Final System Corrections & Validation Closure (2026-12-18)
- Added unified `inspect_corpus_and_index_health()` in `src/ragnarok/storage/database.py` and wired it into `/api/stats`, `/api/metrics`, and `rag stats` so missing, locked, invalid-schema, and `isolated_blocked` databases are explicitly reported with `None`/`N/A` counts (never `0`) and BM25/Dense index artifacts are validated.
- Upgraded `OperationalMetricsStore` (`src/ragnarok/core/telemetry.py`) and FastAPI `/api/query` + `/api/chat/stream` to track `received`, `in_progress`, mutually exclusive `terminal_outcomes`, streaming cancellation, and `empty_context_abstained` vs `model_abstained`.
- Hardened strict SHA-256 manifest validation in `RAGnarok-Research/scripts/reconciliation/reconcile_final_evaluation.py` (schema, required cohorts/artifacts, hex SHA-256, path-traversal, duplicate keys) and added 10 regression tests in `RAGnarok-Research/tests/test_manifest_validation.py`.
- Synchronized `notes/system/api.md`, `notes/system/storage_index.md`, `notes/developer/testing.md`, `notes/CHANGELOG.md`, and refreshed Playwright UI screenshots.

## Phase 5 — Operational Telemetry, Interface Synchronization & Provenance Closure (2026-12-17)
- Added thread-safe `OperationalMetricsStore` and canonical metric catalog in `src/ragnarok/core/telemetry.py` (`N/A` for unobserved latencies, zero fabricated defaults).
- Wired live operational telemetry recording into `POST /api/query` and `POST /api/chat/stream`, added `GET /api/metrics` and `GET /api/metrics/report`, and replaced hardcoded Phase 6 benchmark payloads on `/api/benchmarks` with a deprecated compatibility alias.
- Synchronized `src/ragnarok/api/static/index.html` and `app.js` with the 7-section Operational Telemetry dashboard and refreshed UI screenshots via headless Playwright verification.
- Implemented SHA-256 manifest verification in `RAGnarok-Research/scripts/reconciliation/reconcile_final_evaluation.py` (`30` files verified against `ORIGINAL_ARTIFACT_MANIFEST.json`).
- Synchronized `notes/` documentation (`api.md`, `architecture.md`, `development.md`, `CHANGELOG.md`).
