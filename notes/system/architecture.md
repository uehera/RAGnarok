# RAGnarok System Architecture

RAGnarok is a **local-first, zero-daemon Retrieval-Augmented Generation (RAG) engine** built for fast CPU execution, verifiable document synthesis, and multi-layered adversarial defense. Storage, lexical search, dense vector search, cross-encoder reranking, and 4-Way Guardrails all run **in-process** without external database daemons or Docker.

---

## 1. Design Philosophy & Core Decisions

| Principle | Implementation | Design Rationale |
|---|---|---|
| **Zero-Daemon Local Execution** | Embedded **DuckDB** (`data/db/ragnarok.duckdb`), **Tantivy** (Rust BM25), **USearch INT8** (quantized HNSW), **FastEmbed** ONNX (`384`-d), and **FlashRank** ONNX reranking. | Eliminates external DB servers and network hops while supporting incremental single-document add/delete. |
| **Fast Mode Default + Preserved RAES Core** | **Fast Mode** (`raes.enabled = false`) uses the 4-Way Guardrail Shield for `2–4s` interactive CPU latency. **RAES-OPT** (`raes.enabled = true`, frozen `8ae98f3`) routes to `legacy` (`BM25s + TurboVec`) for exact research parity. | Keeps interactive chat fast on CPU without sacrificing the frozen RAES research architecture. |
| **Precision + Context Preservation** | **Two-Stage Parent-Child Chunking** indexes **500-token child chunks** (`50`-token overlap) and expands hits to **2000-token parent passages** within a `4000`-token smart budget. | Small child chunks give sharp lexical/dense matching; parent passages preserve full surrounding context. |
| **4-Way Defense-in-Depth** | Independent guards at **Input**, **Document Ingestion**, **Context Screening**, and **Streaming Output** (with surgical line-level de-fanging, SHA-256 clean-chunk cache, and canary tripwires). | Stops Indirect Prompt Injection (IPI), corpus poisoning, and credential/prompt leaks while preserving clean technical context. |
| **Self-Healing Index Sync** | `sync_indexes_if_needed()` verifies DuckDB chunk UUIDs against Tantivy and USearch on `rag ui` startup and auto-reindexes on mismatch. | Prevents stale search indexes after manual DB edits or interrupted writes. |
| **Air-Gapped Client Experience** | Single-page Web UI bundles all vendor JS/CSS/fonts locally (`DOMPurify`, `Marked`, `KaTeX`, `Chart.js`) with zero external CDN dependencies. | Works offline in restricted environments with XSS protection. |

---

## 2. Decoupled System Topology

```mermaid
flowchart TD
    subgraph ClientLayer["0. Client Transport & Gateway Layer"]
        WEB["Single-Page Web UI<br>(Chat, Library, Vault, Metrics)"]
        CLI["Terminal Interfaces<br>(rag chat / rag dev / rag query)"]
        WEB --> API["FastAPI Gateway (/api/*)<br>• SSE Stream: POST /api/chat/stream<br>• Sync API: POST /api/query"]
    end

    subgraph WritePath["1. Ingestion & Indexing Pipeline (Write Path)"]
        direction TB
        RAW["Source Docs (.pdf, .md, .txt, .docx,<br>.csv, .json, .html, code)"] --> S01["01: Staging & Document Guard<br>• SHA-256 Deduplication<br>• Format-Aware Parsing (PyMuPDF4LLM / DOCX / UTF-8)<br>• DocumentSecurityGuard (IPI Defense)"]
        S01 -- "Threat Detected" --> QUA[("Quarantine Vault (data/quarantine/)<br>• Isolated Payload + Forensic JSON")]
        S01 -- "Clean Document" --> S02["02: Hierarchical Parent-Child Chunking<br>• Parent Sections (2000 tokens)<br>• Child Chunks (500 tokens, 50 overlap)"]
        S02 --> S03["03: Atomic Storage & Incremental Indexing<br>• DuckDB Transaction + Chunk SHA-256 Cache<br>• Incremental Add / Single-Doc Delete"]

        subgraph StorageTriad["Storage & Search Triad (Startup-Synced)"]
            S03 --> DDB[("DuckDB Vault & EvidenceRegistry<br>• documents, parent_chunks, chunks, jobs<br>• schema_migrations, guard_verdict cache")]
            S03 --> TAN[("Tantivy Lexical Index (Rust)<br>• Incremental BM25 (en_stem)<br>• Single-Document Term Deletion")]
            S03 --> USR[("USearch INT8 Dense Index<br>• 384-d Quantized HNSW (vectors.usearch)<br>• Bidirectional Keymap (vectors.keymap.json)")]
        end
    end

    subgraph ReadPath["2. Guarded Query & Synthesis Pipeline (Read Path)"]
        direction TB
        API & CLI --> INST{"Instant Reply?<br>(Hi / Hello / Identity)"}
        INST -- "Match" --> FAST["0ms Predefined Reply (No LLM)"]
        INST -- "Query" --> S04["04: Input Guard (Tier 1 + Tier 2)<br>• Fast-Path Regex & Normalization (&lt; 1 ms)<br>• Educational Cyber-Query Escalation<br>• Multi-Turn Split-Payload Check"]
        S04 -- "Threat Intercepted" --> REF["Immediate Security Refusal"]
        S04 -- "Safe" --> S05["05: Hybrid & Multi-Hop Retrieval<br>• Query-Aware Filename Filter<br>• Tantivy + USearch INT8 → Weighted RRF<br>• Optional Self-RAG / Multi-Hop / FlashRank"]
        S05 --> S06["06: Parent Expansion, Budget & Context Guard<br>• DuckDB Parent Lookup + Smart Token Budget<br>• SHA-256 Clean-Chunk Cache + Poison Spike Check<br>• Surgical Line-Level De-Fanging"]
        S06 --> S07["07: Streaming LLM & Output Guard<br>• LiteLLM (Groq / Gemini / Ollama Fallback)<br>• 64-char SpeculativeStreamSanitizer + Canary Tripwire<br>• Numeric Integrity + Citation Normalization"]
        S07 --> OUT["Verified Answer + Citations + Evidence Receipt"]
    end

    DDB -. "Parent Window & Clean Cache" .-> S06
    TAN -. "Lexical Candidates" .-> S05
    USR -. "Semantic Candidates" .-> S05
```

---

## 3. Write Path & Read Path Summary

### Write Path (Ingestion → Dual Indexing)
1. **Staging & Deduplication:** Computes streaming SHA-256; skips already-stored checksums idempotently.
2. **Format Parsing:** Extracts `.pdf` via `PyMuPDF4LLM`, `.docx` via `python-docx`/XML, and `.md`, `.txt`, `.csv`, `.json`, `.html`, and code files into structured text/Markdown.
3. **Document Guard & Quarantine:** Screens content for IPI payloads; malicious files are quarantined to `data/quarantine/` with JSON forensics (`0%` database contamination).
4. **Parent-Child Chunking & DuckDB Commit:** Splits into `2000`-token parents and `500`-token children (`50`-token overlap) and commits atomically to DuckDB.
5. **Incremental Dual Indexing:** Adds/deletes document chunks directly in **Tantivy** (`data/indexes/tantivy/`) and **USearch INT8** (`data/indexes/usearch/`).

### Read Path (Query → Verified Answer)
1. **Instant Conversational Fast-Path:** Greetings and identity questions return deterministic replies in `0ms` with zero retrieval or LLM calls.
2. **Input Guard:** Blocks direct injections and multi-turn split payloads in `< 1 ms` while escalating benign educational/cybersecurity questions (`What is prompt injection...`) instead of false-blocking.
3. **Retrieval & Context Assembly:** Applies query-aware filename filters, runs **Tantivy + USearch INT8**, fuses with **weighted RRF**, optionally decomposes multi-hop clauses and reranks with **FlashRank**, and packs parents within `4000` tokens.
4. **Context Security Guard:** Skips already-verified clean chunks via DuckDB `chunk_sha256` cache, detects rank-divergence poison spikes, and surgically redacts only malicious lines while keeping clean technical sentences.
5. **Generation, Citations & Output Guard:** Streams via `LiteLLM` (with rate-limit handling and optional Ollama fallback) through `SpeculativeStreamSanitizer` (PII/secret redaction + session canary tripwire), verifies numeric integrity, normalizes `[1, 2]` citations, strips ghost citations, and attaches a SHA-256 provenance receipt.

---

## 4. Storage Layout (`data/`)

| Store / Path | Purpose | Key Artifacts |
|---|---|---|
| **DuckDB** (`data/db/ragnarok.duckdb`) | Relational store, chunk lineage, SHA-256 guard cache, RAES audit tables | `documents`, `parent_chunks`, `chunks`, `processing_jobs`, `schema_migrations`, `evidence_*` |
| **Tantivy** (`data/indexes/tantivy/`) | Incremental Rust BM25 (`en_stem` tokenizer) | `meta.json`, Tantivy segment files |
| **USearch INT8** (`data/indexes/usearch/`) | Quantized 384-d cosine HNSW vector index | `vectors.usearch`, `vectors.keymap.json` |
| **Legacy Fallback** (`data/indexes/bm25/`, `dense/`) | Preserved when `raes.enabled = true` or `indexing.backend = "legacy"` | `manifest.json`, `chunk_ids.json`, `index.tvim`, `id_map.json` |
| **Quarantine** (`data/quarantine/`) | Isolated adversarial documents + JSON threat reports | `<uuid>_<filename>`, `<uuid>.json` |
