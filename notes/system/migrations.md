# RAGnarok Migration, Freeze & Locking Report

This document summarizes the major architectural migrations, research freeze decisions, runtime locks, and modularization steps completed to transition **RAGnarok** into a **local-production, CPU-first RAG system** (`v1.1-opt` → `v1.2-opt`).

> [!NOTE]
> **Project Identity Split:** **RAES-OPT** is permanently frozen as the completed academic research contribution, while **RAGnarok** is the standalone local-production RAG system powered by **DuckDB + Tantivy + USearch INT8 + FlashRank ONNX + 4-Way Guardrails**.

---

## 1. Key Architectural Decisions

| Area | Before | After (Current Production) | Rationale |
|---|---|---|---|
| **Security Architecture** | `RAES-OPT` neural assessors active in query path | **4-Way Guardrails** (Input, Document, Context, Output) | Eliminates multi-second CPU NLI overhead while maintaining defense-in-depth (`0.00%` corpus contamination, `100%` surgical clean-fact retention). |
| **RAES Governance** | Toggleable via `raes.enabled` alone | **Frozen & Locked Off** (`raes.locked = true`, `raes.enabled = false`) | Prevents accidental activation of heavy research codepaths in production while keeping frozen RAES tests working. |
| **Search Indexes** | `BM25s + TurboVec` (`bm25/`, `dense/`) | **Tantivy (Rust BM25) + USearch INT8 (384-d HNSW)** | Enables incremental single-document add/delete, `~4x` dense memory reduction, and `<100 ms` warm CPU retrieval. |
| **Database Sync** | Manual `rag reindex` required after edits | **Automatic Startup Sync** (`sync_indexes_if_needed()`) | Automatically heals DuckDB ↔ Tantivy/USearch UUID or count mismatches on `rag ui` startup. |
| **API & CLI Structure** | Monolithic `routes.py` (`1,697` lines) & `cli/main.py` (`1,074` lines) | Modular `api/routers/` (5 modules) & `cli/commands/` (4 modules) | Improves maintainability while preserving all imports, CLI aliases, and test monkeypatch targets. |

---

## 2. RAES-OPT Freeze & Production Lock

- **Frozen Research Scope:** `src/ragnarok/raes/`, `assessors/`, `policy/`, `graph/`, `optimizer/`, `evidence/`, and `gateway/` remain untouched as the frozen `RAES-OPT` research archive. Experimental `RAES-OPT-Code` remains excluded and archived.
- **Runtime Config Lock (`config.toml` & `core/config.py`):**
  - `[raes]` sets `locked = true` and `enabled = false`.
  - `load_config()` enforces `raes.enabled = False` with a warning if `raes.locked` is `True`.
- **RAES-Free Default UX:** Default Web UI (`app.js`) and `rag chat` (`repl.py`) display **`4-Way Guardrails · SHA-256 Evidence Receipt`** instead of RAES research labels.

> [!IMPORTANT]
> **Parity Preservation:** Isolated RAES research tests construct in-memory `RaesConfig` instances and automatically route to `legacy` (`BM25s + TurboVec`) when `raes.enabled = true`. Normal production runs never touch `bm25/` or `dense/`.

---

## 3. Storage, Indexing & Pipeline Migrations

### 3.1 DuckDB + Tantivy + USearch INT8 Migration
- **Schema Migration (`scripts/migrations/003_raes_optimized_schema.sql`):** Added `schema_migrations` tracking, `chunk_sha256` guard-verdict caching, and `vector_key` tracking for incremental USearch key deletion.
- **Incremental Indexing (`src/ragnarok/indexing/`):** Replaced full-corpus rebuilds with `TantivyLexicalIndex` (`en_stem`) and `USearchDenseIndex` (`i8` cosine + `vectors.keymap.json`).
- **Diagnostics Cleanup (`core/diagnostics.py`):** `rag doctor` verifies `tantivy` and `usearch` imports and `data/indexes/{tantivy,usearch}/` paths, keeping `bm25/` and `dense/` out of active production checks.

### 3.2 Ingestion, Retrieval & Guardrail Upgrades
- **Ingestion (`ingestion/parser.py`):** Expanded from `.pdf`/`.md`/`.txt` to `.docx`, `.csv`, `.tsv`, `.json`, `.jsonl`, `.html`, and source code files.
- **Retrieval & Citations:** Added query-aware filename filtering, weighted RRF (`k=60`), FlashRank ONNX (`ms-marco-TinyBERT-L-2-v2`), opt-in multi-hop decomposition, citation normalization, ghost-citation stripping, and optional local Ollama fallback readiness.
- **4-Way Guardrails Precision:**
  - **Input Guard:** Tier-1 jailbreak/override rules (`83.33%` sync TPR) + educational cybersecurity escalation (`0.00%` FPR).
  - **Document Guard:** Quoted educational-example masking (`_QUOTED_EDUCATIONAL_EXAMPLE_RE`) eliminating false-positive quarantines on security docs (`0.00%` FPR, `100.00%` TPR).
  - **Context Guard:** DuckDB `chunk_sha256` cache + dual-score poison-spike detector + surgical line-level de-fanging (`100.00%` injection neutralization, `100.00%` clean-fact retention).
  - **Output Guard:** 64-char `SpeculativeStreamSanitizer`, session `CANARY-<hex>` tripwire, `verify_numeric_citation_integrity()`, and SHA-256 provenance receipts.

---

## 4. Verification & Benchmark Report

- **Code Quality & Regression Suites:**
  - `ruff check` and `ty check` clean across refactored modules.
  - Core post-split & lock verification suite: **`98 passed`** (`test_cli.py`, `test_cli_repl_ui_updates.py`, `test_config.py`, `test_curated_comprehensive_suite.py`, `test_api.py`, `test_pipeline_health.py`).
  - Guardrails suite: **`65 passed`** (`test_guardrails.py`, `test_guardrails_hardening.py`, `test_curated_comprehensive_suite.py`).
- **System Benchmark (`benchmarks/ragnarok_system/`, 20 docs + 10 distractors, 25 queries):**
  - **Hybrid RRF Retrieval:** `0.94` Recall@1, `0.98` Recall@3, `1.000` MRR@10, `0.985` nDCG@10.
  - **CPU Latency:** Warm `p50 = 98.82 ms`, `p95 = 180.04 ms` (Hybrid + FlashRank).
  - **Security:** `0.00%` corpus contamination, `0.00%` Document/Input/Output FPR, `100.00%` canary catch and surgical clean-fact retention.
