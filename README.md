# RAGnarok

**A local-first, security-hardened Retrieval-Augmented Generation (RAG) engine built for fast CPU execution, verifiable citations, and multi-layered adversarial defense.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Release](https://img.shields.io/badge/release-v1.1--opt-0F766E)](notes/CHANGELOG.md)
[![Storage](https://img.shields.io/badge/storage-DuckDB%20%2B%20Tantivy%20%2B%20USearch%20INT8-1D4ED8)](notes/system/storage_index.md)
[![Embeddings](https://img.shields.io/badge/embeddings-FastEmbed-4F46E5)](notes/system/tech_stack.md)
[![Reranker](https://img.shields.io/badge/reranker-FlashRank%20ONNX-7C3AED)](notes/system/retrieval.md)
[![Frontend](https://img.shields.io/badge/frontend-HTML%20%2B%20CSS%20%2B%20JS-EA580C)](notes/system/tech_stack.md)
[![Security](https://img.shields.io/badge/security-4--Way%20Guardrails-B91C1C)](notes/system/guardrails.md)
[![License](https://img.shields.io/badge/license-MIT-334155)](LICENSE)

RAGnarok runs completely in-process on commodity CPU hardware with zero external database daemons or Docker containers. It pairs embedded **DuckDB** storage, incremental **Tantivy** (Rust BM25) + **USearch INT8** (quantized HNSW) retrieval, and **FlashRank** ONNX reranking with a **4-Way Guardrail Shield** and preserved **RAES-OPT** evidence governance.

> [!NOTE]
> **What's New in `v1.1.opt` (Local-Production Migration):**
> RAGnarok has migrated from `BM25s + TurboVec` to incremental **Tantivy + USearch INT8** with **automatic DuckDB ↔ index startup sync**, expanded ingestion (**`.pdf`, `.md`, `.txt`, `.docx`, `.csv`, `.json`, `.html`, and code files**), **Fast Mode** default (`raes.enabled = false` for `2–4s` CPU latency), **4-Way Guardrails + Phase 1/2 upgrades** (educational cyber-query escalation, surgical line-level de-fanging, SHA-256 clean-chunk cache, streaming canary tripwire, numeric integrity check), and **0ms instant conversational replies**.

---

## Contents

- [Scope & Boundaries](#scope--boundaries)
- [Architecture at a Glance](#architecture-at-a-glance)
- [Key Capabilities](#key-capabilities)
- [Quick Start](#quick-start)
- [Interfaces (`rag ui`, `rag chat`, `rag dev`)](#interfaces)
- [Testing & Verification](#testing--verification)
- [Documentation (`notes/`)](#documentation)
- [License](#license)

---

## Scope & Boundaries

> [!IMPORTANT]
> **Repository & Isolation Boundaries (`RAGnarok` vs. `RAGnarok-Research`):**
> - **This repository (`RAGnarok`)** is the **local-production RAG system**. Frozen `RAES-OPT` (`8ae98f3`) remains intact as an opt-in research/high-assurance subsystem (`raes.enabled = true`, routing to `legacy` `BM25s + TurboVec` for exact parity). Experimental `RAES-OPT-Code` (`e6c7260`) is archived and **not** merged into production.
> - **Private research repository (`RAGnarok-Research`)** holds frozen Sets 1–4 experimental evidence (`900` case instances, `5,225` logical outcomes, frozen 20 December 2026), ablation runners, and manuscript artifacts.
> - **Test Isolation Boundary:** All automated tests run with `RAGNAROK_FORBID_PROD_DB=1`, ensuring `data/db/ragnarok.duckdb` is never read or mutated during testing.

See the full release history in [CHANGELOG.md](notes/CHANGELOG.md).

---

## Architecture at a Glance

```mermaid
flowchart LR
    UP["Docs (.pdf, .md, .txt, .docx,<br>.csv, .json, .html, code)"] --> DG["Document Guard<br>(IPI Quarantine)"]
    DG --> CH["Parent-Child Chunker<br>(2000 / 500 / 50)"]
    CH --> DB[("DuckDB + Tantivy<br>+ USearch INT8")]
    Q["User Query"] --> IG["Input Guard<br>(Tier 1 + Educational + Tier 2)"]
    IG --> RET["Hybrid Retrieval<br>Tantivy + USearch INT8 → RRF → FlashRank"]
    DB -. "Startup Sync & Parent Lookup" .-> RET
    RET --> CG["Context Guard<br>(Clean Cache + Surgical Pruning)"]
    CG --> GEN["LiteLLM Stream + Output Guard<br>(Canary + PII Redact + Citations)"]
```

---

## Key Capabilities

- **Multi-Format Ingestion & Chunking:** Layout-aware `.pdf` (`PyMuPDF4LLM`), `.docx`, `.csv`, `.json`, `.html`, `.md`, `.txt`, and source code parsing with SHA-256 deduplication and `2000`/`500`/`50` parent-child chunking.
- **Incremental Local Indexing:** Rust-backed **Tantivy** BM25 (`en_stem`) and **USearch INT8** cosine HNSW (`384`-d `BAAI/bge-small-en-v1.5` via FastEmbed ONNX) with single-document deletion and automatic startup sync (`sync_indexes_if_needed`).
- **Smart Retrieval & Context Packing:** Query-aware filename filtering, weighted Reciprocal Rank Fusion (`k=60`), optional Self-RAG gate (`--self-rag`), multi-hop clause decomposition (`--multi-hop`), `FlashRank` ONNX reranking, and whole-parent `4000`-token budgeting.
- **4-Way Security Shield:**
  1. **Input Guard:** `<1ms` Tier 1 fast-path, educational cybersecurity query escalation, multi-turn split-payload detection, and Tier 2 semantic classifier.
  2. **Document Guard:** Pre-ingestion IPI screening isolating threats to `data/quarantine/` (`0%` database contamination).
  3. **Context Guard:** DuckDB `chunk_sha256` clean-chunk cache, rank-divergence poison spike detection, and surgical line-level de-fanging.
  4. **Output Guard:** `64`-char `SpeculativeStreamSanitizer`, session canary tripwire, numeric integrity check, multi-citation normalization, and ghost-citation stripping.
- **Preserved RAES-OPT Core:** Full `PRA`, `IRA`, `InRA`, `CRA`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, `EvidenceRegistry`, and `UniversalGenerationGateway` available when `raes.enabled = true`.

---

## Quick Start

### 1. Install & Configure
```bash
git clone https://github.com/uehera/RAGnarok.git
cd RAGnarok

# Provision Python 3.12 and dependencies into .venv/
uv sync

# Configure provider keys (e.g., GROQ_API_KEY, GEMINI_API_KEY, or OLLAMA_API_BASE)
cp .env.example .env
```

### 2. Verify, Ingest & Query
```bash
# Run 6-point environment and DuckDB check
uv run rag doctor

# Ingest sample corpus into DuckDB + Tantivy + USearch INT8
uv run rag ingest corpora/multihop_demo/

# Inspect stored documents, chunks, and index readiness
uv run rag stats

# Run a single grounded query with latency waterfall & provenance
uv run rag query "What is Project Atlas?" --multi-hop -w -p
```

---

## Interfaces

| Interface | Command | Purpose |
|---|---|---|
| **Web UI (Air-Gapped SPA)** | `uv run rag ui` | FastAPI + SSE UI at `http://127.0.0.1:8000` with **Chat**, **Library**, **Vault**, and **Metrics** views. |
| **RAG Chat (Terminal REPL)** | `uv run rag chat` (`rag -c`) | Multi-turn conversational shell with `/sources`, `/source <N>`, `/strategy`, `/rerank`, and `/multihop`. |
| **RAG Dev (Developer Deck)** | `uv run rag dev` (`rag -dev`) | Interactive workspace for `ingest`, `reindex`, `stats`, `doctor`, and isolated `rag test <probe>` checks. |

---

## Testing & Verification

```bash
# Curated all-in-one suite (uploads, Tantivy/USearch, RRF, Self-RAG, Multi-Hop, 4-Way Guardrails, API)
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit/test_curated_comprehensive_suite.py

# Full unit + integration regression suite (excluding Playwright browser E2E)
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit tests/integration --ignore=tests/integration/test_stage4_browser_ui_e2e.py

# Linting
uv run ruff check src/ tests/
```

---

## Documentation

- [Documentation Index](notes/index.md)
- [System Architecture](notes/system/architecture.md) · [Tech Stack](notes/system/tech_stack.md) · [API Reference](notes/system/api.md)
- [Ingestion](notes/system/ingestion.md) · [Storage & Indexing](notes/system/storage_index.md) · [Retrieval](notes/system/retrieval.md) · [Context](notes/system/context.md) · [Generation](notes/system/generation.md)
- [4-Way Guardrails](notes/system/guardrails.md) · [RAES-OPT & Gateway](notes/system/raes.md)
- [Developer Guides](notes/developer/index.md) · [Setup](notes/developer/setup.md) · [CLI Reference](notes/developer/cli.md) · [Testing](notes/developer/testing.md)
- [Research Overview & Scope](notes/research/overview.md)

---

## License

See [LICENSE](LICENSE).
