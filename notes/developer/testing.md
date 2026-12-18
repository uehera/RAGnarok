# RAGnarok Testing Framework & Verification Guide

RAGnarok uses **pytest** (`pytest >=8.2.0`, `pytest-asyncio` in `strict` mode, and `Playwright` for headless Chromium UI E2E) to verify unit invariants, RAES governance, API/CLI/REPL contracts, chaos recovery, and end-to-end pipeline health—while strictly isolating every test run from production data.

---

## 1. Test Suite Architecture (`tests/`)

The repository inventory comprises **487 collected test cases** across **79 test files** (`79` modules + `conftest.py` + `tests/data/golden_dataset.json`). Note that `487` is a collected inventory count—not an executed CI pass count (`P4.6` archived offline CI passed `406` tests excluding evals, alongside `5` focused E2E tests and `97` cross-phase regression tests, while live semantic evaluations such as `P6.2` are executed separately):

| Directory | Files | Test Cases | Scope & Responsibility |
|---|---:|---:|---|
| `tests/unit/` | 23 | 185 | Core module tests: config, parsing, chunking, DuckDB storage/isolation, BM25s/TurboVec indexing & manifest parity, retrieval, context, guardrails, gateway, `EvidenceRegistry`, CLI, and REPLs. |
| `tests/integration/` | 7 | 39 | FastAPI REST/SSE tests (`test_api.py`), Playwright browser E2E (`test_stage4_browser_ui_e2e.py`), multi-hop retrieval, upload/quarantine safeguards, and the dedicated **Pipeline Health Suite** (`test_pipeline_health.py`). |
| `tests/raes/` | 9 | 55 | RAES assessors (`PRA`, `IRA`, `InRA`, `CRA`), `SecurityEligibilityPolicy` modes, `EvidenceGraphBuilder`, `EvidenceOptimizer`, readiness, and supply-chain checks. |
| `tests/phases/` | 30 | 149 | Regression gates covering ONNX export/parity, calibration datasets, P2–P6 gateway/grounding/snapshot integrity, and Stage C diagnostics. |
| `tests/evals/` | 4 | 41 | Deterministic Golden Dataset (`tests/data/golden_dataset.json`), RAGAS, and P6.1/P6.2 generation evaluation tests. |
| `tests/battle/` | 6 | 18 | Stress and resilience tests: `test_adversarial.py`, `test_chaos.py` (rollback/crash recovery), `test_concurrency.py`, `test_drift.py`, `test_profiling.py`, and `test_slas.py`. |
| **Total** | **79** | **487** | **Complete isolated verification suite (`RAGNAROK_FORBID_PROD_DB=1`)** |

---

## 2. Pytest Configuration & Registered Markers (`pyproject.toml`)

`pyproject.toml` configures `[tool.pytest.ini_options]` with:
- `addopts = "-p no:deepeval"` (prevents DeepEval plugin startup overhead during normal pytest runs)
- `testpaths = ["tests"]`
- `asyncio_mode = "strict"` (async tests explicitly declare `@pytest.mark.asyncio`)

| Marker | Purpose | Example Usage |
|---|---|---|
| `pipeline_health` | End-to-end workflow and pipeline health inspection tests | `uv run pytest -m pipeline_health -v` |
| `security` | Security boundary, guardrail, and gateway integrity tests | `uv run pytest -m security -v` |
| `browser` | Playwright browser UI end-to-end tests | `uv run pytest -m browser -v` |
| `onnx` | Real ONNX model artifact and parity tests | `uv run pytest -m onnx -v` |
| `slow` | Long-running evaluation or model-loading tests | `uv run pytest -m "not slow" -q` |

---

## 3. Database & Filesystem Isolation (`tests/conftest.py`)

RAGnarok enforces strict isolation so tests **never** read or mutate production databases or user corpora:

1. **Production DuckDB Protection (`enforce_db_isolation`):**
   - Session-scoped `autouse=True` fixture sets `RAGNAROK_FORBID_PROD_DB=1` for the entire pytest session and calls `close_all_pools()` on teardown.
   - `assert_safe_db_path()` (`src/ragnarok/storage/database.py`) raises `PermissionError` if any code attempts to open `data/db/ragnarok.duckdb` or `data/experiments/`.
2. **Per-Test & Session Fixtures:**
   - `isolated_db_pool`: Creates a fresh `tmp_path / "isolated_test.duckdb"` pool with schema initialized for safe parallel/isolated execution.
   - `live_db_pool`: Session-scoped temporary DuckDB file initialized via `resolve_repo_path(...)`.
   - `repo`: Wraps `RelationalRepository.insert_document` to track created `document_id`s and delete them automatically in `finally:`.
   - `isolated_paths`: Provisions isolated `tmp_path/{staging,raw,parsed}` directories.
3. **CWD Independence:** Shared fixtures and test suites resolve repository assets via `resolve_repo_path(...)`, so `pytest` behaves identically regardless of working directory.

---

## 4. Workflow & Pipeline Health Inspection Suite

Located in `tests/integration/test_pipeline_health.py` (`@pytest.mark.pipeline_health`), this dedicated suite verifies **both** healthy end-to-end continuity and explicit failure/tamper detection across interconnected subsystems:

| Test Case | What It Verifies |
|---|---|
| `test_pipeline_health_full_sync_and_streaming_continuity` | Full Write + Read path: `IngestionPipeline` → DuckDB & `EvidenceRegistry` → `ReindexService` (`BM25s` + `TurboVec`) → `retrieve_and_assemble_context` → `RaesPipeline` → `UniversalGenerationGateway` (`execute_async` & `execute_stream`) → `[1]` citation resolution. |
| `test_pipeline_health_broken_or_empty_index_degrades_safely` | Missing/empty BM25s and TurboVec directories return `[]` candidates cleanly without crashing or fabricating context. |
| `test_pipeline_health_raes_fail_closed_blocks_fallback` | Simulated `RaesPipeline.run` failure with `allow_fallback_on_error=False` raises `RaesFallbackBlockedError` / `RaesUnavailableError` and blocks generation. |
| `test_pipeline_health_gateway_tamper_and_stream_interruption` | Mid-stream provider outages propagate cleanly instead of returning truncated verified text; mutating `parent_chunks` in DuckDB post-retrieval triggers `GatewaySecurityViolation`. |
| `test_pipeline_health_input_and_output_guardrails` | `InputGuard` blocks prompt injection (`INJECTION_VIOLATION_MESSAGE`); `scan_and_redact_secrets` redacts `GROQ_KEY` and `EMAIL` with `[REDACTED <TYPE>]`. |
| `test_pipeline_health_api_and_cli_surface_parity` | Verifies FastAPI `/api/stats`, `/api/metrics` (and deprecated `/api/benchmarks`), `/api/query` (`422` validation), and CLI `doctor` + `stats` against an isolated DuckDB path. |
| `test_phase5_operational_metrics_and_config` | Verifies `AppConfig` & RAES-OPT readiness, all DuckDB/index health states (`online`, `missing`, `invalid_schema`, `isolated_blocked`, concurrent access), mutually exclusive telemetry lifecycle counters, and Metrics UI sync. |

---

## 5. Essential Test & Quality Commands

```bash
# 1. Fast Workflow & Pipeline Health check (~15s)
uv run pytest -m pipeline_health -v

# 2. Integration, API, Browser UI & RAES suites
uv run pytest tests/integration/ tests/raes/ -q

# 3. Core unit, battle chaos & phase validation suites
uv run pytest tests/unit/ tests/battle/ tests/phases/ -q

# 4. Complete verification suite (all unit, integration, RAES, phase, eval & battle tests)
uv run pytest -q

# 5. CLI wrapper for unit + integration suites
uv run rag test auto

# 6. Linting & static type checks
uv run ruff check src/ tests/
uv run ty check src/ragnarok/
uv run pyright src/ragnarok/api/ src/ragnarok/cli/
```
