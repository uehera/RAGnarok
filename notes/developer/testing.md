# Testing & Verification Guide

RAGnarok uses **pytest** (`pytest-asyncio` in `strict` mode) with **automatic production database isolation** so tests and benchmarks never touch `data/db/ragnarok.duckdb` or user corpora.

---

## 1. Isolation Guarantee (`RAGNAROK_FORBID_PROD_DB=1`)

`tests/conftest.py` enforces `RAGNAROK_FORBID_PROD_DB=1` for every pytest session. Any attempt to open `data/db/ragnarok.duckdb` raises `PermissionError` immediately. Tests and benchmarks use isolated `tmp_path` DuckDB files, temporary `Tantivy`/`USearch` directories, and temporary quarantine folders.

---

## 2. Test Suites Overview

| Directory / File | Focus |
|---|---|
| `tests/unit/test_curated_comprehensive_suite.py` | **Curated all-in-one suite** covering multi-format uploads, dedup, quarantine, path safety, Tantivy, USearch INT8, weighted RRF, Self-RAG, Multi-Hop, startup index sync, 4-Way Guardrails, citations, and API health/metrics. |
| `tests/unit/test_cli.py` & `test_cli_repl_ui_updates.py` | Typer CLI (`rag`/`commands/`), `rag chat` REPL (`4-Way Guardrails` default status), and `rag dev` shell dispatch. |
| `tests/unit/test_config.py` & `test_db_isolation.py` | `config.toml` schema validation, `raes.locked` runtime guard, and DuckDB isolation enforcement. |
| `tests/unit/test_guardrails.py` & `test_guardrails_hardening.py` | 4-Way Guardrails precision: Input Tier-1/educational escalation, Document quoted-example masking & quarantine, Context Aho-Corasick & surgical line de-fanging, Output canary tripwire & numeric integrity. |
| `tests/unit/test_tantivy_usearch_indexing.py` | Incremental Tantivy + USearch INT8 build, search, and single-document delete. |
| `tests/unit/test_parser_formats.py` | `.csv`, `.json`, `.html`, `.docx`, and code file parsing. |
| `tests/unit/test_rrf_and_context_opt.py` | Weighted RRF, query-aware document filters, and token-budget packing. |
| `tests/integration/test_api.py` | FastAPI sub-routers (`api/routers/`): `/api/health`, `/api/ingest`, `/api/query`, `/api/chat/stream`, `/api/documents`, `/api/metrics`. |
| `tests/integration/test_pipeline_health.py` | End-to-end sync/streaming continuity, fail-closed checks, and tamper detection. |
| `tests/raes/`, `tests/phases/`, `tests/battle/`, `tests/evals/` | Frozen RAES-OPT research parity, phase regressions, adversarial/chaos, and Golden Dataset suites. |

---

## 3. Common Test, Lint & Type Commands

```bash
# 1. Fast curated comprehensive suite (~25s)
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit/test_curated_comprehensive_suite.py

# 2. Core post-hardening & split verification suite
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q \
  tests/unit/test_cli.py \
  tests/unit/test_cli_repl_ui_updates.py \
  tests/unit/test_config.py \
  tests/unit/test_curated_comprehensive_suite.py \
  tests/integration/test_api.py \
  tests/integration/test_pipeline_health.py

# 3. Guardrails & indexing focused check
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit/test_guardrails.py tests/unit/test_guardrails_hardening.py tests/unit/test_tantivy_usearch_indexing.py

# 4. Full unit + integration regression suite (excluding Playwright browser E2E)
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit tests/integration --ignore=tests/integration/test_stage4_browser_ui_e2e.py

# 5. Pipeline health marker suite
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -m pipeline_health -v

# 6. Linting & static type checks
uv run ruff check src/ tests/ benchmarks/
uv run ty check src/
```

---

## 4. Production System Benchmarks (`benchmarks/ragnarok_system/`)

Separate from the frozen RAES-OPT research benchmarks, RAGnarok includes an isolated 4-pillar system benchmark covering **Retrieval (20 docs / 25 queries)**, **4-Way Guardrails (TPR/FPR/F1)**, **CPU Latency & Memory Footprint**, and **Citation/Grounding Integrity**:

```bash
# Deterministic Pillars 1-4 (0 LLM cost, ~35s)
RAGNAROK_FORBID_PROD_DB=1 uv run python benchmarks/ragnarok_system/run_benchmark.py

# Optional: include live LLM end-to-end Pillar 4B (Faithfulness, E2E ASR, Over-Refusal)
RAGNAROK_FORBID_PROD_DB=1 uv run python benchmarks/ragnarok_system/run_benchmark.py --live-e2e
```

Results are written to `benchmarks/ragnarok_system/results/latest_results.json` and `benchmarks/ragnarok_system/results/RAGNAROK_BENCHMARK_REPORT.md`.
