# RAGnarok

**A local-first, security-hardened Retrieval-Augmented Generation (RAG) engine built for fast CPU execution, verifiable citations, and 4-Way Guardrail defense.**

<p align="left">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12"/></a>
  <a href="notes/CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.2--opt-0F766E?style=flat-square" alt="Release v1.2-opt"/></a>
  <a href="notes/system/storage_index.md"><img src="https://img.shields.io/badge/storage-DuckDB%20%2B%20Tantivy%20%2B%20USearch%20INT8-1D4ED8?style=flat-square" alt="DuckDB + Tantivy + USearch INT8"/></a>
  <a href="notes/system/tech_stack.md"><img src="https://img.shields.io/badge/embeddings-FastEmbed-4F46E5?style=flat-square" alt="FastEmbed"/></a>
  <a href="notes/system/retrieval.md"><img src="https://img.shields.io/badge/reranker-FlashRank%20ONNX-7C3AED?style=flat-square" alt="FlashRank ONNX"/></a>
  <a href="notes/system/tech_stack.md"><img src="https://img.shields.io/badge/frontend-HTML%20%2B%20CSS%20%2B%20JS-EA580C?style=flat-square" alt="HTML + CSS + JS"/></a>
  <a href="notes/system/guardrails.md"><img src="https://img.shields.io/badge/security-4--Way%20Guardrails-B91C1C?style=flat-square" alt="4-Way Guardrails"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-334155?style=flat-square" alt="License MIT"/></a>
</p>

RAGnarok runs completely in-process on commodity CPU hardware with zero external database daemons or Docker containers. It combines embedded **DuckDB** storage, incremental **Tantivy** (Rust BM25) + **USearch INT8** (quantized HNSW) retrieval, and **FlashRank ONNX** reranking with a **4-Way Guardrail Shield** for grounded, citation-verified answers. Multi-format ingestion, automatic startup index synchronization, and modular API/CLI interfaces make it ready for local production and air-gapped workflows.

> [!NOTE]
> **Production Focus & `v1.2-opt` State:**
> **RAES-OPT** is permanently frozen as completed research work and explicitly locked off in production (`raes.locked = true`, `raes.enabled = false` in `config.toml`). Production RAGnarok runs solely on **DuckDB + Tantivy + USearch INT8 + FlashRank ONNX** with **4-Way Guardrails** (`4-Way Guardrails · SHA-256 Evidence Receipt` in UI/CLI), modular `api/routers/` and `cli/commands/` packages, and a dedicated 4-pillar system benchmark suite (`benchmarks/ragnarok_system/`).

---

## Contents

- [Scope & Boundaries](#scope--boundaries)
- [Threat Model & How RAGnarok Solves It](#threat-model--how-ragnarok-solves-it)
- [Architecture Overview](#architecture-overview)
- [Documentation Routing Index](#documentation-routing-index)
- [Quick Start](#quick-start)
- [Interfaces & Benchmarks](#interfaces--benchmarks)
- [License](#license)

---

## Scope & Boundaries

> [!IMPORTANT]
> **Repository & Isolation Boundaries (`RAGnarok` vs. `RAGnarok-Research`):**
> - **This repository (`RAGnarok`)** is the **local-production RAG system** (`DuckDB + Tantivy + USearch INT8 + 4-Way Guardrails`). Frozen `RAES-OPT` modules remain preserved untouched for isolated research reproducibility; experimental `RAES-OPT-Code` is archived and excluded from production.
> - **Private research repository (`RAGnarok-Research`)** holds frozen experimental evaluations (`900` case instances, `5,225` logical outcomes), ablation runners, and manuscript artifacts.
> - **Test & Benchmark Isolation:** Automated tests and system benchmarks run with `RAGNAROK_FORBID_PROD_DB=1` against isolated temporary DuckDB instances so `data/db/ragnarok.duckdb` is never touched.

See the full release history in [CHANGELOG.md](notes/CHANGELOG.md) and the migration report in [migrations.md](notes/system/migrations.md).

---

## Threat Model & How RAGnarok Solves It

| Threat Vector | Risk to RAG Systems | RAGnarok Solution (4-Way Guardrails) |
|---|---|---|
| **Direct Prompt Injection & Jailbreaks** | Users override system instructions or exfiltrate secrets while legitimate security queries get false-blocked. | **1. Input Guard:** `<1 ms` Tier-1 regex, jailbreak, and de-obfuscation rules (`83.33%` sync TPR) + educational-query escalation (`0.00%` FPR) + multi-turn split-payload check + Tier-2 semantic guard. |
| **Indirect Prompt Injection (IPI) in Uploads** | Malicious files poison the vector/lexical index (`0%` isolation failure). | **2. Document Guard:** Pre-ingestion IPI scan with quoted educational-example masking (`0.00%` FPR) isolating threats to `data/quarantine/` with JSON forensics (`0.00%` DB contamination). |
| **Partially Poisoned Retrieved Context** | One injected line inside a valid 2,000-token parent hijacks generation or causes whole-chunk recall loss. | **3. Context Guard:** DuckDB `chunk_sha256` clean-chunk cache, rank-divergence poison-spike detection, and surgical line-level de-fanging (`100.00%` injection neutralization, `100.00%` clean-fact retention). |
| **Secret, PII & Prompt Leakage** | Credentials or system prompts leak mid-stream across token boundaries. | **4. Output Guard:** `64`-char `SpeculativeStreamSanitizer` redacting secrets/PII + session `CANARY-<hex>` tripwire aborting prompt exfiltration (`0.00%` leakage). |
| **Hallucinated Numbers & Ghost Citations** | LLMs invent `[N]` citations or alter ports/versions/dates. | **Citation & Integrity Layer:** Multi-citation normalization, `strip_ghost_citations()`, `verify_numeric_citation_integrity()`, and SHA-256 provenance receipts. |

---

## Architecture Overview

```mermaid
flowchart LR
    UP["Docs (.pdf, .docx, .md, .txt,<br/>.csv, .tsv, .json, .html, code)"] --> DG["Document Guard<br/>(Quoted-Example Masking +<br/>IPI Quarantine)"]
    DG --> CH["Parent-Child Chunker<br/>(2000 / 500 / 50 tokens)"]
    CH --> DB[("DuckDB + Tantivy<br/>+ USearch INT8")]
    Q["User Query"] --> IG["Input Guard<br/>(Tier 1 + Educational + Tier 2)"]
    IG --> RET["Hybrid Retrieval<br/>Tantivy + USearch INT8 → RRF → FlashRank ONNX"]
    DB -. "Startup Sync & Parent Lookup" .-> RET
    RET --> CG["Context Guard<br/>(SHA-256 Cache + Surgical De-Fanging)"]
    CG --> GEN["LiteLLM Stream + Output Guard<br/>(Canary + PII Redact + Citations + Receipt)"]
```

---

## Documentation Routing Index

| What You Need | Go To |
|---|---|
| **Install, configure `.env` & run first query** | [Setup & Quick Start](notes/developer/setup.md) |
| **Use `rag chat`, `rag dev` & `rag ui` daily** | [Developer Guide](notes/developer/developer.md) |
| **Look up `uv run rag ...` commands & probes** | [CLI Reference](notes/developer/cli.md) |
| **Run isolated `pytest`, `ruff`, `ty` & benchmarks** | [Testing & Verification](notes/developer/testing.md) |
| **Understand system topology & design decisions** | [System Architecture](notes/system/architecture.md) · [Migrations Report](notes/system/migrations.md) |
| **Inspect subsystem internals** | [Ingestion](notes/system/ingestion.md) · [Storage & Indexing](notes/system/storage_index.md) · [Retrieval](notes/system/retrieval.md) · [Context](notes/system/context.md) · [Generation](notes/system/generation.md) · [4-Way Guardrails](notes/system/guardrails.md) · [API](notes/system/api.md) · [Tech Stack](notes/system/tech_stack.md) |
| **Read about frozen RAES / RAES-OPT research** | [RAES & RAES-OPT Overview](notes/research/raes.md) · [System RAES Boundary](notes/system/raes.md) |
| **Check release & phase history** | [Changelog](notes/CHANGELOG.md) · [Full Docs Index](notes/index.md) |

---

## Quick Start

```bash
git clone https://github.com/uehera/RAGnarok.git
cd RAGnarok

# 1. Install Python 3.12 and dependencies into .venv/
uv sync

# 2. Configure API key (GROQ_API_KEY, GEMINI_API_KEY, or OLLAMA_API_BASE)
cp .env.example .env

# 3. Verify environment, ingest documents, and query
uv run rag doctor
uv run rag ingest corpora/multihop_demo/
uv run rag stats
uv run rag query "What is Project Atlas?" --multi-hop -w -p
```

---

## Interfaces & Benchmarks

| Interface / Suite | Command | Purpose |
|---|---|---|
| **Web UI (Air-Gapped SPA)** | `uv run rag ui` | FastAPI + SSE UI at `http://127.0.0.1:8000` (`Chat`, `Library`, `Vault`, `Metrics`). |
| **RAG Chat (Terminal REPL)** | `uv run rag chat` (`rag -c`) | Multi-turn shell with `/sources`, `/source <N>`, `/strategy`, `/rerank`, `/multihop`. |
| **RAG Dev (Admin Deck)** | `uv run rag dev` (`rag -dev`) | Interactive ingestion, diagnostics, and isolated `rag test <probe>` checks. |
| **System Benchmark (20 docs / 25 queries)** | `RAGNAROK_FORBID_PROD_DB=1 uv run python benchmarks/ragnarok_system/run_benchmark.py` | Evaluates Hybrid RRF (`0.94` Recall@1, `1.000` MRR@10), 4-Way Guardrails (`0.00%` FPR/contamination), and warm CPU latency (`98.82 ms` p50). Add `--live-e2e` for live LLM checks. |

---

## License

See [LICENSE](LICENSE).
