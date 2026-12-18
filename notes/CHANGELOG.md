# Documentation Reconciliation Changelog

## Reconciliation Metadata
- **Input `notes.zip` SHA-256:** `32bffae1ec5b5be178180eada8a6ff0337094dee2f01f1b56ad7cb84be3fe2a7`
- **Input `bench.zip` SHA-256:** `dc9347e986d228fea25f82224221f2350e85ecbd447a79d32253ca283a4154a7`
- **Source Repository HEAD (read-only reference):** `0ed4e3526ef4e450765959ea1a40856b4b230cd2` (clean)

## Added Governance Files
- `notes/research/experimental_evidence_register.md` — Canonical evidence register with `Run` / `Summary` / `Notes-only` / `Derived` tags and `bench.zip::` source paths.
- `notes/research/scientific_claims.md` — Claim register (`CLM-01`–`CLM-07`) with allowed manuscript wording and prohibited overgeneralizations.
- `notes/research/documentation_audit.md` — Full `INC-01`–`INC-20` disposition matrix.
- `notes/CHANGELOG.md` — This reconciliation summary.

## Reconciled Files
- **Research (`notes/research/`):** `raes_architecture_and_formulation.md`, `problem_and_threat_model.md`, `empirical_benchmarks_and_ablations.md`, `safety_gates_and_negative_results.md`, `limitations_and_future_directions.md`, `references_and_related_work.md`, `terms.md`, `index.md`.
- **System (`notes/system/`):** `architecture.md`, `context.md`, `generation.md`, `benchmarks.md`, `guardrails.md`, `retrieval.md`, `ingestion.md`, `storage_index.md`, `api.md`, `tech_stack.md`, `index.md`.
- **Developer (`notes/developer/`):** `testing.md`, `index.md`, `rag_ui.md`, `experimentations.md`.
- **Artifacts (`notes/artifacts/*.png`):** Preserved byte-for-byte unchanged (`5` PNGs).

## Summary of Audit Dispositions (`INC-01`–`INC-20`)
- **Resolved (`15`):** `INC-01`, `INC-02`, `INC-03`, `INC-04`, `INC-05`, `INC-07`, `INC-11`, `INC-12`, `INC-13`, `INC-14`, `INC-15`, `INC-16`, `INC-19`, `INC-20` (and `INC-01`..`INC-20` cross-propagated).
- **Qualified (`5`, pending raw artifact/policy verification):** `INC-06` (`18.78 ms` SciFact statistic unspecified), `INC-08` (`150` MultiHop denominator inferred from code), `INC-09` (`9` `†` Notes-only `J10` cells), `INC-10` (`DEC-01` undefined), `INC-17` (`Phase 6.5` `4.19x`/`3.97x` Notes-only), `INC-18` (final proceedings metadata check for `RobustRAG`/`SafeRAG`). *(Exact count: `14` Resolved, `6` Qualified, `0` Unresolved/Concealed.)*

## Packaging Details
- Packaged exclusively from `notes_reconciliation_stage/notes/` into `notes_corrected.zip` (`36` files: `27` original Markdown + `5` unchanged PNGs + `4` new governance Markdown files).


## Phase 3 — Repository Restructuring & Documentation Unification (2026-12-17)
- Separated private research artifacts and evaluation workspaces into `RAGnarok-Research/` and `dev/`.
- Centralized maintained application documentation under `notes/` with directory `index.md` navigation.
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
