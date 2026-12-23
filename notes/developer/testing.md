# Testing & Verification Guide

RAGnarok uses **pytest** (`pytest-asyncio` in `strict` mode) with **automatic production database isolation** so tests never touch `data/db/ragnarok.duckdb` or user corpora.

---

## 1. Isolation Guarantee (`RAGNAROK_FORBID_PROD_DB=1`)

`tests/conftest.py` sets `RAGNAROK_FORBID_PROD_DB=1` for every pytest session. Any accidental attempt to open `data/db/ragnarok.duckdb` raises `PermissionError` immediately. All tests use `tmp_path` DuckDB instances, temporary `Tantivy`/`USearch` directories, and temporary quarantine folders.

---

## 2. Test Suites Overview

| Directory / File | Focus |
|---|---|
| `tests/unit/test_curated_comprehensive_suite.py` | **Curated all-in-one suite** covering Tier-1 + `.docx` uploads, dedup, quarantine, path safety, Tantivy, USearch INT8, weighted RRF, Self-RAG, Multi-Hop, startup index sync, 4-Way Guardrails (educational queries, surgical pruning, canary tripwire, numeric integrity), citations, and API health/metrics. |
| `tests/unit/test_tantivy_usearch_indexing.py` | Incremental Tantivy + USearch INT8 build, search, and single-document delete. |
| `tests/unit/test_guardrails_hardening.py` | Phase 1 & 2 guardrail precision (Aho-Corasick, clean-chunk cache, educational escalation, canary, numeric checks). |
| `tests/unit/test_parser_formats.py` | `.csv`, `.json`, `.html`, `.docx`, and code file parsing. |
| `tests/unit/test_rrf_and_context_opt.py` | Weighted RRF, query-aware document filters, and token-budget packing. |
| `tests/integration/test_api.py` | FastAPI `/api/health`, `/api/ingest`, `/api/query`, `/api/chat/stream`, `/api/documents`, `/api/metrics`. |
| `tests/integration/test_pipeline_health.py` | End-to-end sync/streaming continuity, fail-closed checks, and tamper detection. |
| `tests/unit/`, `tests/raes/`, `tests/phases/`, `tests/battle/`, `tests/evals/` | Full component, RAES research, chaos/adversarial, and Golden Dataset suites. |

---

## 3. Common Test & Lint Commands

```bash
# 1. Fast curated comprehensive suite (~25s)
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit/test_curated_comprehensive_suite.py

# 2. Full unit + integration regression suite (excluding Playwright browser E2E)
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit tests/integration --ignore=tests/integration/test_stage4_browser_ui_e2e.py

# 3. Guardrails & indexing focused check
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit/test_guardrails_hardening.py tests/unit/test_tantivy_usearch_indexing.py tests/integration/test_api.py

# 4. Pipeline health marker suite
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -m pipeline_health -v

# 5. Linting & static checks
uv run ruff check src/ tests/
```
