# RAGnarok

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![uv](https://img.shields.io/badge/uv-Fast%20Packaging-DE5FE9?style=for-the-badge&logo=astral&logoColor=white)](https://github.com/astral-sh/uv)
[![DuckDB](https://img.shields.io/badge/DuckDB-Embedded%20OLAP-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org)
[![FastEmbed](https://img.shields.io/badge/FastEmbed-ONNX%20Embeddings-2BA02C?style=for-the-badge)](https://github.com/qdrant/fastembed)
[![FastAPI](https://img.shields.io/badge/FastAPI-API%20Gateway-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

**A local-first, zero-daemon Retrieval-Augmented Generation (RAG) engine featuring hierarchical parent-child chunking, parallel hybrid + multi-hop retrieval (BM25s + TurboVec FastEmbed ONNX + FlashRank), RAES Evidence Governance, and an offline-bundled Web UI with real-time SSE streaming and empirical Metrics.**

[Quickstart](#quickstart) • [Architecture](docs/ARCHITECTURE.md) • [Research Collection](docs/RESEARCH_COLLECTION.md) • [Interfaces](#interfaces) • [Testing](#testing)

</div>

---

## Core Capabilities

- **Zero-Daemon Embedded Stack:** In-process **DuckDB** relational storage + `EvidenceRegistry`, memory-mapped **TurboVec** (`BAAI/bge-small-en-v1.5` 384-d), **BM25s** sparse lexical search, and cached **FlashRank** cross-encoder reranking—no Docker or external database servers required.
- **Hybrid & Multi-Hop Retrieval (`run_multihop_search`):** Combines BM25s and TurboVec via Reciprocal Rank Fusion ($k=60$) and expands compound/temporal queries with Hop-1 entity bridge phrases and date/version anchors (`MultiHop-RAG` `Joint@20: 77.33% -> 84.00%`).
- **RAES Evidence Governance (`allow_fallback_on_error=False`):** Evaluates retrieved passages across Provenance (`PRA`), Instruction (`IRA`), Integrity (`InRA`), and Conflict (`CRA`) assessors, backed by read-through LRU caches, single-transaction audit batching, and live DB hash tamper checks (`Tamper Shield`, `Conflict Radar`).
- **Multi-Surface Guardrails:**
  - `InputGuard` Tier 1 + Tier 2 (sub-millisecond encoding normalization + semantic screening that permits benign definitional queries).
  - `DocumentSecurityGuard` pre-chunking quarantine (`100%` BIPIA attack detection, `0.00%` DB contamination).
  - `OutputGuard` + sliding-window stream sanitization + 1:1 `[Source N]` citation binding (`0.00%` ghost citations).
  - Neural `j10` and `c09` classifiers remain transparently gated (`enabled=False`) pending GPU LoRA calibration (`<= 2%` FPR on `NotInject`).
- **100% Offline Web UI & Enterprise Metrics:** All frontend dependencies (`DOMPurify`, `Marked`, `Highlight.js`, `KaTeX` + `.woff2` fonts, `Chart.js`) are bundled locally under `src/ragnarok/api/static/vendor/` with zero external CDN calls, featuring a 4-tab **Metrics** dashboard (`12` charts + verification matrices) and collapsible **RAES Evidence Ledger**.

---

## Quickstart

### 1. Install Dependencies
```bash
uv sync
```

### 2. Configure Environment
```bash
cp .env.example .env
# Add your GROQ_API_KEY (or LiteLLM-compatible key) in .env
```

### 3. Launch Web UI, CLI, or REPL
```bash
# Start Web UI + FastAPI Server (http://127.0.0.1:8000/)
uv run ragnarok ui

# Interactive Chat REPL
uv run ragnarok chat

# Developer Workspace (ingestion, component probes, evals)
uv run ragnarok dev

# System & RAES Governance Status
uv run ragnarok stats
uv run ragnarok raes
```

*(For multi-hop UI testing, upload the 3 sample files in `corpora/multihop_demo/` and toggle Multi-Hop on.)*

---

## Empirical Highlights

| Benchmark / Ablation | Scope | Key Result |
| :--- | :--- | :--- |
| **BEIR SciFact** (Hybrid RRF) | 300 queries | `0.7332` nDCG@10 · `85.11%` Recall@10 (`18.78 ms` p50) |
| **ACL RGB & BIPIA** | 100 + 100 cases | `100%` Noise Robustness · `98%` Neg. Rejection · `100%` ADR / `0%` DCR |
| **P6.2 Live Groq Adjudication** | 40 queries / 105 claims | `100.0%` Faithfulness · `98.1%` Groundedness · `0.0%` Hallucination |
| **Phase B MultiHop-RAG Ablation** | 200 queries / 609 articles | `Joint@10`: `58.0% -> 60.67%` · `Joint@20`: `77.33% -> 84.00%` |
| **Phase C `C09` (`cra_conflict_v3`)** | 80 pairs | `FPR`: `50.0% -> 2.50%` (-95% relative) at `92.5%` Recall |

Full methodology, `CI95` bounds, and `J01..J10` meta-calibration results are documented in [docs/RESEARCH_COLLECTION.md](docs/RESEARCH_COLLECTION.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Testing

Tests enforce `RAGNAROK_FORBID_PROD_DB=1` via `tests/conftest.py` so `data/db/ragnarok.duckdb` is never modified:

```bash
# Integration, API, Browser UI E2E & RAES suites
RAGNAROK_FORBID_PROD_DB=1 uv run pytest tests/integration/ tests/raes/

# Core unit & Phase validation suites
RAGNAROK_FORBID_PROD_DB=1 uv run pytest tests/unit/ tests/phases/

# Lint check
uv run ruff check src/
```

---

## License

MIT — see [LICENSE](LICENSE).
