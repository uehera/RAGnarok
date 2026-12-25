# RAGnarok System Architecture

RAGnarok is a **local-first, zero-daemon Retrieval-Augmented Generation (RAG) engine** built for fast CPU execution, verifiable document synthesis, and multi-layered adversarial defense. Storage, lexical search, dense vector search, cross-encoder reranking, and **4-Way Guardrails** all run **in-process** without external database daemons or Docker.

> [!NOTE]
> **RAES-OPT Status in Production:** `RAES-OPT` is **permanently frozen as research work and locked off** in production (`raes.locked = true`, `raes.enabled = false` in `config.toml`). Production RAGnarok runs exclusively on **DuckDB + Tantivy + USearch INT8 + FlashRank ONNX** with **4-Way Guardrails** (`4-Way Guardrails · SHA-256 Evidence Receipt` in UI/CLI). Legacy `bm25/` and `dense/` directories are excluded from active production checks and retained only for isolated RAES research parity.

---

## 1. Design Philosophy & Core Decisions

| Principle | Implementation | Design Rationale |
|---|---|---|
| **Zero-Daemon Local Execution** | Embedded **DuckDB** (`data/db/ragnarok.duckdb`), **Tantivy** (Rust BM25), **USearch INT8** (quantized HNSW), **FastEmbed** ONNX (`384`-d), and **FlashRank** ONNX reranking. | Eliminates external DB servers and network hops while supporting incremental single-document add/delete. |
| **RAES Locked Off in Production** | `raes.locked = true` and `raes.enabled = false` in `config.toml`; `load_config()` enforces `enabled = False` if locked. | Keeps interactive queries fast on CPU (`~100 ms` warm pre-generation) while preserving frozen `RAES-OPT` modules untouched for research. |
| **Precision + Context Preservation** | **Two-Stage Parent-Child Chunking** indexes **child chunks** (`500`-token target, `50`-token overlap) and expands hits to **parent passages** (`2000`-token target) within a `4000`-token budget. | Small child chunks give sharp lexical/dense matching; parent passages preserve full surrounding context. |
| **4-Way Defense-in-Depth** | Independent guards at **Input**, **Document Ingestion**, **Context Screening**, and **Streaming Output** (with quoted educational-example masking, SHA-256 clean-chunk cache, surgical line de-fanging, and canary tripwires). | Stops Indirect Prompt Injection (IPI), corpus poisoning, and credential/prompt leaks while keeping `0.00%` FPR on educational security docs. |
| **Modular API & CLI** | FastAPI sub-routers under `src/ragnarok/api/routers/` and Typer command modules under `src/ragnarok/cli/commands/`. | Separates health, chat, document, metrics, and diagnostic concerns cleanly while preserving backward-compatible entrypoints. |
| **Self-Healing Index Sync** | `sync_indexes_if_needed()` verifies DuckDB chunk UUIDs against Tantivy and USearch on `rag ui` startup and auto-reindexes on mismatch. | Prevents stale search indexes after manual DB edits or interrupted writes. |
| **Air-Gapped Client Experience** | Single-page Web UI bundles all vendor JS/CSS/fonts locally (`DOMPurify`, `Marked`, `KaTeX`, `Chart.js`) with zero external CDN dependencies. | Works offline in restricted environments with XSS protection. |

---

## 2. System Topology

```mermaid
flowchart TD
    subgraph ClientLayer["0. Client Transport & Modular Interface Layer"]
        WEB["Single-Page Web UI<br/>(Chat, Library, Vault, Metrics)"]
        CLI["Modular Typer CLI (cli/commands/)<br/>• interactive (dev, ui) · query_chat (query, chat)<br/>• corpus (add, ingest, reindex, reset) · diagnostics (stats, doctor)"]
        WEB --> API["FastAPI Sub-Routers (api/routers/)<br/>• health (/health, /warmup, /ready, /stats)<br/>• chat (/query, /chat/stream) · documents (/ingest, /library, /quarantine)<br/>• metrics (/metrics, /metrics/report)"]
    end

    subgraph WritePath["1. Ingestion & Indexing Pipeline (Write Path)"]
        direction TB
        RAW["Source Docs (.pdf, .md, .txt, .docx,<br/>.csv, .json, .html, code)"] --> S01["01: Staging & Document Guard<br/>• SHA-256 Deduplication<br/>• Format-Aware Parsing (PyMuPDF4LLM / DOCX / UTF-8)<br/>• DocumentSecurityGuard (Quoted-Example Masking + IPI Check)"]
        S01 -- "Threat Detected" --> QUA[("Quarantine Vault (data/quarantine/)<br/>• Isolated Payload + Forensic JSON")]
        S01 -- "Clean Document" --> S02["02: Hierarchical Parent-Child Chunking<br/>• Parent Sections (2000 tokens)<br/>• Child Chunks (500 tokens, 50 overlap)"]
        S02 --> S03["03: Atomic Storage & Incremental Indexing<br/>• DuckDB Transaction + Chunk SHA-256 Cache<br/>• Incremental Add / Single-Doc Delete"]

        subgraph StorageTriad["Active Production Storage & Search Triad"]
            S03 --> DDB[("DuckDB Store<br/>• documents, parent_chunks, chunks, jobs<br/>• schema_migrations, guard_verdict cache")]
            S03 --> TAN[("Tantivy Lexical Index (Rust)<br/>• Incremental BM25 (en_stem)<br/>• Single-Document Term Deletion")]
            S03 --> USR[("USearch INT8 Dense Index<br/>• 384-d Quantized HNSW (vectors.usearch)<br/>• Bidirectional Keymap (vectors.keymap.json)")]
        end
    end

    subgraph ReadPath["2. Guarded Query & Synthesis Pipeline (Read Path)"]
        direction TB
        API & CLI --> INST{"Instant Reply?<br/>(Hi / Hello / Identity)"}
        INST -- "Match" --> FAST["0ms Predefined Reply (No LLM)"]
        INST -- "Query" --> S04["04: Input Guard (Tier 1 + Tier 2)<br/>• Fast-Path Regex, Jailbreak & Normalization (&lt; 1 ms)<br/>• Educational Cyber-Query Escalation<br/>• Multi-Turn Split-Payload Check"]
        S04 -- "Threat Intercepted" --> REF["Immediate Security Refusal"]
        S04 -- "Safe" --> S05["05: Hybrid & Multi-Hop Retrieval<br/>• Query-Aware Filename Filter<br/>• Tantivy + USearch INT8 → Weighted RRF<br/>• Optional Self-RAG / Multi-Hop / FlashRank"]
        S05 --> S06["06: Parent Expansion, Budget & Context Guard<br/>• DuckDB Parent Lookup + Smart Token Budget<br/>• SHA-256 Clean-Chunk Cache + Poison Spike Check<br/>• Surgical Line-Level De-Fanging"]
        S06 --> S07["07: Streaming LLM & Output Guard<br/>• LiteLLM (Groq / Gemini / Ollama Fallback)<br/>• 64-char SpeculativeStreamSanitizer + Canary Tripwire<br/>• Numeric Integrity + Citation Normalization"]
        S07 --> OUT["Verified Answer + Citations + SHA-256 Receipt"]
    end

    DDB -. "Parent Window & Clean Cache" .-> S06
    TAN -. "Lexical Candidates" .-> S05
    USR -. "Semantic Candidates" .-> S05
```

---

## 3. Package & Module Map

| Layer | Package Path | Key Responsibilities |
|---|---|---|
| **API Layer** | `src/ragnarok/api/` | `app.py` lifespan + static SPA; `routes.py` aggregator; `routers/{shared,health,chat,documents,metrics}.py`. |
| **CLI Layer** | `src/ragnarok/cli/` | `main.py` Typer root; `commands/{interactive,query_chat,corpus,diagnostics}.py`; `repl.py`, `dev_shell.py`, `probes.py`. |
| **Ingestion** | `src/ragnarok/ingestion/` | `staging.py` (SHA-256 dedup), `parser.py` (multi-format), `chunker.py` (parent-child), `pipeline.py`. |
| **Storage** | `src/ragnarok/storage/` | `database.py` (`DatabasePool`, health inspection, `RAGNAROK_FORBID_PROD_DB`), `repository.py`. |
| **Indexing** | `src/ragnarok/indexing/` | `tantivy_lexical.py`, `usearch_dense.py`, `reindexer.py` (`sync_indexes_if_needed`). |
| **Retrieval & Context** | `src/ragnarok/retrieval/`, `context/` | Hybrid RRF, FlashRank ONNX reranker, Self-RAG, Multi-Hop, token-budgeted parent assembly. |
| **4-Way Guardrails** | `src/ragnarok/guardrails/` | `input_guard.py`, `document_guard.py`, `context_guard.py`, `output_guard.py`, `service.py`. |
| **Generation** | `src/ragnarok/generation/` | `synthesizer.py`, `fallback.py`, `rate_limiter.py`, `citations.py`. |
| **Frozen Research** | `src/ragnarok/raes/`, `evidence/`, `gateway/` | Frozen `RAES-OPT` modules (locked off in production via `raes.locked = true`). |

---

## 4. Storage Layout (`data/`)

| Store / Path | Status | Purpose & Key Artifacts |
|---|---|---|
| **DuckDB** (`data/db/ragnarok.duckdb`) | Active | Relational store (`documents`, `parent_chunks`, `chunks`, `processing_jobs`, `schema_migrations`, `guard_verdict` cache). |
| **Tantivy** (`data/indexes/tantivy/`) | Active | Incremental Rust BM25 lexical index (`meta.json`, segment files). |
| **USearch INT8** (`data/indexes/usearch/`) | Active | Quantized 384-d cosine HNSW dense index (`vectors.usearch`, `vectors.keymap.json`). |
| **Quarantine** (`data/quarantine/`) | Active | Isolated adversarial uploads + JSON threat audit reports (`<uuid>_<filename>`, `<uuid>.json`). |
| **Legacy Indexes** (`data/indexes/bm25/`, `dense/`) | Research-Only | Retained only for isolated `RAES-OPT` parity when `raes.enabled = true`; excluded from production checks. |
