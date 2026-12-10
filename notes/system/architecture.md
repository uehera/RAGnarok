# RAGnarok System Architecture

RAGnarok is a **local-first, zero-daemon Retrieval-Augmented Generation (RAG) engine** built for verifiable document synthesis, adversarial robustness, and fail-closed evidence governance. Unlike traditional RAG stacks that require external vector databases, message queues, or container orchestration, RAGnarok runs its entire storage, lexical search, dense vector search, cross-encoder reranking, and security governance pipeline **in-process** on commodity CPU hardware.

---

## 1. Design Philosophy & Core Principles

| Principle | What It Means in Practice | Why It Matters |
|---|---|---|
| **Zero-Daemon Local Execution** | Embedded **DuckDB** (`data/db/ragnarok.duckdb`), in-process **BM25s** sparse indexes, **TurboVec** (`IdMapIndex`) dense vector indexes, **FastEmbed** ONNX embeddings, and **FlashRank** ONNX reranking. | Eliminates external database servers, Docker dependencies, and network hops between storage and retrieval. |
| **Decoupled Write & Read Paths** | Document ingestion/indexing (**Write Path**) and query/synthesis (**Read Path**) operate as independent pipelines sharing a consistent storage triad. | Prevents heavy document parsing or batch embedding from blocking interactive chat latency. |
| **Precision + Context Preservation** | **Two-Stage Parent-Child Chunking** indexes small **500-token child chunks** (with 50-token overlap) for exact search matching, while expanding to **2000-token parent passages** for LLM synthesis. | Small chunks match queries accurately without diluting semantic vectors; large parent blocks give the LLM full surrounding context. |
| **Defense-in-Depth Security** | Three independent security boundaries: **DocumentSecurityGuard** at ingestion, **InputGuard** before retrieval, and **OutputGuard + SpeculativeStreamSanitizer** during/after generation. | Stops Indirect Prompt Injection (IPI), corpus poisoning, and credential/PII leaks even if an external document or LLM behaves adversarially. |
| **Fail-Closed RAES Governance** | `RaesPipeline`, `EvidenceRegistry`, and `UniversalGenerationGateway` enforce `allow_fallback_on_error = false`, per-item `verify_request()`, and live DuckDB `verify_version()` checks. | Prevents unverified or tampered items from bypassing per-item screening (`version_snapshot_hash=''` by default in `RaesPipeline`; `compute_evidence_snapshot_hash` is an available helper). |
| **Air-Gapped Client Experience** | Web SPA bundles all JavaScript, CSS, and font assets locally under `src/ragnarok/api/static/vendor/` with strict HTTP security headers. | Works completely offline in restricted environments with zero external CDN dependencies. |

---

## 2. Decoupled System Topology

RAGnarok separates its architecture into three layers: **Client & Gateway Surfaces**, the **Ingestion & Indexing Pipeline (Write Path)**, and the **Guarded Query & Synthesis Pipeline (Read Path)**.

```mermaid
flowchart TD
    subgraph ClientLayer["0. Client Transport & Gateway Layer"]
        WEB["Single-Page Web UI<br>(Chat, Library, Vault, Metrics)"]
        CLI["Terminal Interfaces<br>(rag chat / rag dev / rag query)"]
        WEB --> API["FastAPI Gateway (/api/*)<br>• SSE Stream: POST /api/chat/stream<br>• Sync API: POST /api/query"]
    end

    subgraph WritePath["1. Ingestion & Indexing Pipeline (Write Path)"]
        direction TB
        RAW["Source Documents (.pdf, .md, .txt)"] --> S01["01: Staging & Quarantine<br>• SHA-256 Deduplication<br>• PyMuPDF4LLM Layout Extraction<br>• DocumentSecurityGuard (BIPIA Defense)"]
        S01 -- "Threat Detected" --> QUA[("Quarantine Vault (data/quarantine/)<br>• Isolated Payload + Forensic JSON")]
        S01 -- "Clean Document" --> S02["02: Hierarchical Parent-Child Chunking<br>• Parent Sections (2000 tokens)<br>• Child Chunks (500 tokens, 50 overlap)"]
        S02 --> S03["03: Atomic Storage & Dual Indexing<br>• Batch DuckDB Transaction (executemany)<br>• Staged Atomic Index Swap"]

        subgraph StorageTriad["Storage, Registry & Search Triad"]
            S03 --> DDB[("DuckDB Vault & EvidenceRegistry<br>• documents, parent_chunks, chunks, jobs<br>• evidence_records, assessments, decisions")]
            S03 --> BM25[("BM25s Lexical Index<br>• Sparse CSC Inverted Vocabulary<br>• Exact Term & Identifier Matching")]
            S03 --> TVEC[("TurboVec Dense Index<br>• 384-d FastEmbed ONNX Vectors<br>• Semantic Similarity + UUID Allowlists")]
        end
    end

    subgraph ReadPath["2. Guarded Query & Synthesis Pipeline (Read Path)"]
        direction TB
        API & CLI --> S04["04: Pre-Retrieval Gateway (InputGuard)<br>• Tier 1 Fast-Path De-Obfuscation & Regex (&lt; 1 ms)<br>• Tier 2 Semantic & Topical Gate<br>• Self-RAG & Adaptive Query Router"]
        S04 -- "Threat Intercepted" --> REF["Immediate Security Refusal"]
        S04 -- "Direct Parametric" --> S07
        S04 -- "Corpus Retrieval" --> S05["05: Hybrid & Multi-Hop Retrieval<br>• Parallel BM25s + TurboVec Fanout<br>• Reciprocal Rank Fusion (RRF k=60)<br>• Optional Multi-Hop Bridge + FlashRank Reranker"]
        S05 --> S06["06: Parent Expansion & RAES Governance<br>• DuckDB Parent Lookup (LRU Cached)<br>• PRA / IRA / InRA / CRA + Policy + Optimizer<br>• Whole-Parent Token Budgeting (4000 tokens)"]
        S06 --> S07["07: Universal Generation Gateway & Sanitizer<br>• Verify: admitted && selected && version_valid<br>• Verify Snapshot Hash Against DuckDB<br>• 64-char Speculative Sliding-Window Sanitizer"]
        S07 --> S08["08: Output Guard & Citation Binding<br>• Single-Pass Secret & PII Redaction<br>• 1:1 Inline Citation Resolution ([1], [2])<br>• Ghost Citation Filtering"]
        S08 --> OUT["Verified Answer + Interactive Evidence Cards"]
    end

    DDB -. "Parent Window & Hash Verification" .-> S06
    BM25 -. "Lexical Candidates" .-> S05
    TVEC -. "Semantic Candidates" .-> S05
```

---

## 3. How the Write Path Works (Ingestion to Dual Indexing)

1. **Staging & Deduplication (`StagingService`):** Every incoming file is hashed using streaming SHA-256. If the checksum already exists in DuckDB as a completed document, RAGnarok skips redundant work idempotently.
2. **Layout-Aware Parsing (`DocumentParser`):** PDFs are extracted into structured Markdown via **PyMuPDF4LLM** (preserving headings, lists, and code blocks), while `.md` and `.txt` files are read directly as UTF-8.
3. **Ingestion Security Screening (`DocumentSecurityGuard`):** Before a document enters the searchable corpus, it is scanned for embedded prompt injections (BIPIA-style payloads). Flagged files are moved out of the ingestion stream into `data/quarantine/` alongside a JSON forensic audit record, keeping the DuckDB corpus clean.
4. **Two-Stage Parent-Child Chunking (`TwoStageChunker`):** Clean Markdown is split first along structural headers (`#`, `##`, `###`) into **ParentChunks** (`2000` tokens), and each parent is recursively split into **ChildChunks** (`500` tokens, `50`-token overlap) linked by `parent_chunk_id`.
5. **Atomic Relational Persistence (`RelationalRepository`):** Parent and child chunks are inserted together inside a single DuckDB transaction using batch `executemany` operations, and canonical passage hashes are registered in `EvidenceRegistry`.
6. **Staged Dual Indexing (`ReindexService`):** Both **BM25s** (sparse keyword matching) and **TurboVec** (`384`-d FastEmbed ONNX vectors) are built from DuckDB child chunks and persisted via a staging directory swap (`manifest.json` + mapping sidecars) so an interrupted write never corrupts live indexes.

---

## 4. How the Read Path Works (Query to Verified Answer)

1. **Input Threat Screening (`InputGuard`):**
   - **Tier 1 (`< 1 ms`):** Checks token/character length limits, rejects null/control bytes, normalizes obfuscated encodings, and matches deterministic injection signatures.
   - **Tier 2:** Evaluates semantic injection risk and optional domain topicality (`strict_mode`), while permitting benign definitional or educational queries.
2. **Routing & Pre-Retrieval (`SelfRagGate`, `AdaptiveRouter`, `QueryRewriter`):** Optionally determines whether a query can be answered directly (`direct_parametric`) or requires corpus retrieval (`grounded_rag`), defaulting to `hybrid` search.
3. **Hybrid & Multi-Hop Search:**
   - **BM25s** finds exact terms, identifiers, and error codes.
   - **TurboVec** (`IdMapIndex`) finds semantically related passages using `384`-d cosine similarity and supports UUID metadata allowlists.
   - **Reciprocal Rank Fusion (RRF, $k=60$)** merges both ranked lists without requiring fragile score calibration.
   - When `multi_hop` is enabled, `run_multihop_search()` decomposes compound clauses, extracts Hop-1 entity bridge terms and temporal anchors, and fuses Hop-1 + Hop-2 results.
4. **Cross-Encoder Reranking (`FlashRankCrossEncoder`):** Re-scores the top `15` fused candidates (`top_n=15`) down to the top `10` (`top_k=10`) using CPU-optimized ONNX `ms-marco-MiniLM-L-12-v2` with warm-path caching.
5. **Parent Expansion & RAES Governance (`ContextManagementService` & `RaesPipeline`):**
   - Expands child hits to their full parent passages from DuckDB (accelerated by a `4096`-entry thread-safe LRU cache), preserving retrieval rank order and fitting within the `4000`-token context budget.
   - `RaesPipeline` runs four assessors (**PRA**, **IRA**, **InRA**, **CRA**), applies `SecurityEligibilityPolicy`, builds an `EvidenceGraph`, selects an optimal context subset via `EvidenceOptimizer`, and logs assessments in DuckDB (`record_query_audit_batch()`).
   - Neural classifier gates (`j10.enabled=false`, `c09.enabled=false`) remain explicitly disabled until out-of-distribution false-positive gates are cleared.
6. **Universal Generation Gateway & Output Guard:**
   - Before calling any LLM, `UniversalGenerationGateway` verifies every evidence item's `admitted`, `selected`, and `version_valid` flags (`verify_request()`), checks live DuckDB passage hashes (`verify_version()`), and isolates generation using an in-memory `context_payload` snapshot (`version_snapshot_hash=''` by default in `RaesPipeline`).
   - Tokens stream from **LiteLLM** (with multi-model fallback) through `SpeculativeStreamSanitizer` (`64`-character sliding window) so secrets or PII are redacted (`[REDACTED <TYPE>]`) before reaching the terminal or browser.
   - `OutputGuard` performs single-pass secret/PII redaction and optional grounding verification, and `resolve_citations()` binds inline `[1]`, `[2]` markers to verified parent provenance cards while stripping invented ("ghost") citations.

---

## 5. Data & Index Storage Layout

### 5.1 Embedded DuckDB Tables

| Table | Role | Key Integrity Guarantees |
|---|---|---|
| `documents` | Source file metadata and lifecycle status | `document_id` PK, unique SHA-256 `checksum`, status check (`stored`, `parsing`, `parsed`, `failed`) |
| `parent_chunks` | Coarse `2000`-token synthesis passages | `parent_chunk_id` PK, unique `(document_id, parent_index)` |
| `chunks` | Fine `500`-token search units linked to parents | `chunk_id` PK, `parent_chunk_id` lineage, unique `(document_id, chunk_index)` |
| `processing_jobs` | Asynchronous/stepwise ingestion stage tracker | `job_id` PK, stage state machine (`queued` → `completed` / `failed`) |
| `evidence_records` | Canonical passage hashes and `content_version` | Enables post-retrieval tamper detection in `UniversalGenerationGateway` |
| `evidence_instances` | Per-query retrieved evidence instances | Links query execution to `evidence_records` |
| `evidence_assessments` | Per-item PRA/IRA/InRA/CRA risk scores | Auditable record of pre-generation risk screening |
| `eligibility_decisions` | Policy admission and optimizer selection outcomes | Records final admitted/selected subset per query |

### 5.2 Dual Index Filesystem (`data/indexes/`)

```text
data/indexes/
├── bm25/
│   ├── manifest.json          # format_version=1, backend="bm25s", chunk_count, tokenizer settings
│   ├── chunk_ids.json         # Ordered UUID array matching BM25s document positions
│   ├── data.csc.index.npy     # Sparse CSC matrix values
│   ├── indices.csc.index.npy  # Sparse CSC row indices
│   ├── indptr.csc.index.npy   # Sparse CSC column pointers
│   ├── params.index.json      # BM25s index configuration
│   └── vocab.index.json       # Token vocabulary
└── dense/
    ├── manifest.json          # format_version=1, backend="turbovec", vector_count, dimension=384, model
    ├── id_map.json            # Bidirectional UUID <-> uint64 handle mapping (VectorIdMap)
    └── index.tvim             # TurboVec IdMapIndex binary vector store
```

When all documents are deleted (`sync_after_delete()`), `LexicalIndex.save()` cleanly purges stale BM25s artifacts and updates `manifest.json` (`chunk_count: 0`) so deleted documents can never surface in search results.

---

## 6. Runtime Sequence (End-to-End Query Verification)

```mermaid
sequenceDiagram
    autonumber
    participant User as Web UI / CLI / REPL
    participant Guard as InputGuard (Tier 1 & 2)
    participant Ret as Hybrid Retrieval + Rerank
    participant RAES as RaesPipeline + DuckDB
    participant GW as UniversalGenerationGateway
    participant LLM as LiteLLM Fallback Chain
    participant Out as OutputGuard + Citations

    User->>Guard: Submit Query
    alt Injection or Control-Byte Violation
        Guard-->>User: Security Refusal + Incident Metadata
    else Safe Query
        Guard->>Ret: Strategy + Budget + Multi-Hop Flag
        Ret->>RAES: Ranked Candidates + Parent Expansion
        alt RAES Error (allow_fallback_on_error=false)
            RAES-->>User: Fail-Closed Refusal (HTTP 503)
        else Admitted & Selected Evidence
            RAES->>GW: GatewayEvidenceBundle (Snapshot Hash + Versions)
            GW->>GW: Verify Bundle & Live DuckDB Passage Hashes
            alt Hash or Version Mismatch
                GW-->>User: GatewaySecurityViolation (HTTP 403)
            else Verified
                GW->>LLM: Grounded Prompt + [Source N] Context
                LLM-->>Out: Tokens -> 64-char SpeculativeStreamSanitizer
                Out->>Out: Secret/PII Redact + 1:1 Citation Binding
                Out-->>User: Verified Answer + Evidence Cards + Metrics
            end
        end
    end
```

---

## 7. Package Structure & Operational Surfaces

```text
src/ragnarok/
├── core/        # Typed config (config.toml + .env), path resolution, telemetry, exceptions
├── storage/     # Embedded DuckDB pool, isolation guard, transactional batch repository
├── ingestion/   # SHA-256 staging, PyMuPDF4LLM parser, two-stage parent-child chunker
├── indexing/    # BM25s lexical index, TurboVec dense index, atomic staged ReindexService
├── retrieval/   # Lexical/Dense/Hybrid RRF search, multi-hop bridge, FlashRank reranker, Self-RAG
├── context/     # Parent expansion, rank-preserving token budgeting, [Source N] formatting
├── assessors/   # PRA, IRA, InRA, CRA evidence risk assessors
├── features/    # Feature extraction (code-aware J10 & conflict-aware C09 signals)
├── calibration/ # Dataset validation, splitters, risk calibration profiles
├── policy/      # SecurityEligibilityPolicy (normal, restricted, fail_closed modes)
├── graph/       # EvidenceGraphBuilder modeling support/conflict/redundancy edges
├── optimizer/   # Multi-objective EvidenceOptimizer for final context selection
├── evidence/    # DuckDB-backed EvidenceRegistry with LRU caching & batch tamper checks
├── raes/        # RaesPipeline orchestrator combining assessors, policy, graph, and optimizer
├── guardrails/  # InputGuard, DocumentSecurityGuard, ContextSecurityGuard, OutputGuard
├── gateway/     # UniversalGenerationGateway enforcing snapshot & version integrity
├── generation/  # LiteLLM streaming client, fallback chain, stream sanitizer, citation binding
├── api/         # FastAPI app, security middleware, /api/* routes, offline SPA static assets
├── cli/         # Typer + Rich CLI deck, 14 component probes, RAG Chat & RAG Dev REPLs
└── evals/       # RAGAS, DeepEval golden dataset, BEIR/RGB/BIPIA/MultiHop evaluation runners
```

| Operational Surface | Access Point | Capabilities |
|---|---|---|
| **Web Interface** | `rag ui` (`http://127.0.0.1:8000`) | Interactive Chat + Evidence Drawer, Library upload & index sync, Vault quarantine forensics, and 12-chart Metrics dashboard. |
| **REST & SSE API** | `/api/health`, `/api/stats`, `/api/query`, `/api/chat/stream`, `/api/documents`, `/api/ingest`, `/api/ingest/batch`, `/api/reindex`, `/api/quarantine`, `/api/benchmarks`, `/api/benchmarks/report` | Typed Pydantic validation, optional `hmac.compare_digest` API key auth, `50 MiB` upload caps, and SSE streaming. |
| **CLI Admin Deck** | `uv run rag <command>` | `query`, `ingest`, `add`, `reindex`, `stats`, `raes`, `doctor`, `ui`, and `test <probe>`. |
| **Dual Terminal REPLs** | `rag -c` (**RAG Chat**) & `rag dev` (**RAG Dev**) | Multi-turn conversational Q&A (`/sources`, `/source <N>`, `/strategy`, `/rerank`, `/multihop`, `/status`, `:q`) and developer workspace with `prompt_toolkit` history and tab completion. |
