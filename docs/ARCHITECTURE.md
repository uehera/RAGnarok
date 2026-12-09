# RAGnarok System Architecture

RAGnarok is a local-first, zero-daemon Retrieval-Augmented Generation (RAG) engine built on embedded **DuckDB**, **BM25s**, **TurboVec** (`BAAI/bge-small-en-v1.5` via FastEmbed ONNX), **FlashRank** reranking, and **RAES** (Retrieval-Aware Evidence Screening & Governance).

## 1. End-to-End Pipeline

```mermaid
flowchart TD
    UI["Offline Web SPA (static/vendor/) / CLI (ragnarok chat|dev|query)"] --> API["FastAPI Gateway (/api/chat/stream, /api/query)"]

    subgraph INGEST ["1. Ingestion & Quarantine"]
        UP["File Upload / Batch Ingest"] --> PARSE["PyMuPDF4LLM Layout Parser"]
        PARSE --> DGUARD["DocumentSecurityGuard (BIPIA 100% ADR, 0% DCR)"]
        DGUARD -- "Blocked" --> QUAR["data/quarantine/"]
        DGUARD -- "Clean" --> CHUNK["Hierarchical Parent-Child Chunker"]
        CHUNK --> DB[("DuckDB + EvidenceRegistry")]
        CHUNK --> BM25[("BM25s Lexical Index")]
        CHUNK --> DENSE[("TurboVec Dense Index (384-d)")]
    end

    subgraph RETRIEVE ["2. Hybrid & Multi-Hop Retrieval"]
        API --> IGUARD["InputGuard Tier 1 & Tier 2 (Definitional Refinement)"]
        IGUARD --> ROUTER["Self-RAG & Adaptive Router"]
        ROUTER --> HYBRID["Parallel BM25s + TurboVec + RRF (k=60)"]
        ROUTER -- "Multi-Hop" --> MH["run_multihop_search() (Entity + Temporal Bridge)"]
        HYBRID & MH --> RERANK["FlashRank Cross-Encoder (Cached)"]
    end

    subgraph GOVERN ["3. RAES Governance & Grounded Generation"]
        RERANK --> RAES["RaesPipeline (PRA, IRA, InRA, CRA + Tamper Shield)"]
        RAES --> CTX["ContextFormatter ([Source N] Provenance Map)"]
        CTX --> LLM["UniversalGenerationGateway (Groq / LiteLLM)"]
        LLM --> OUT["OutputGuard + 1:1 Citation Binding + Stream Sanitizer"]
    end
```

## 2. Core Subsystems

- **Storage & Caching (`src/ragnarok/storage/`, `src/ragnarok/evidence/`):**
  - Embedded DuckDB stores `documents`, `parent_chunks`, `chunks`, `processing_jobs`, and RAES audit tables (`evidence_records`, `evidence_instances`, `evidence_assessments`, `eligibility_decisions`).
  - Read-through LRU caches (`4096` entries) in `EvidenceRegistry` and `RelationalRepository` eliminate redundant warm-path DuckDB reads, while `record_query_audit_batch()` consolidates 3 RAES audit writes into 1 transaction and `verify_versions_batch()` continues verifying live chunk hashes for tamper detection.
- **Retrieval & Multi-Hop (`src/ragnarok/retrieval/`):**
  - `run_multihop_search()` decomposes compound clauses (`decompose_multihop_clauses`), extracts Hop-1 entity phrases (`extract_bridge_terms`) and date/version anchors (`extract_temporal_anchors`), and fuses Hop-1 + Hop-2 candidates via RRF.
- **RAES & Guardrails (`src/ragnarok/raes/`, `src/ragnarok/features/`, `src/ragnarok/guardrails/`):**
  - `raes.enabled = True` with fail-closed policy (`allow_fallback_on_error = False`).
  - `InputGuard` Tier 1 + Tier 2 screens incoming prompts while permitting benign definitional/educational queries.
  - `FeatureExtractionPipeline` includes code-aware normalization (`normalize_for_injection_classifier`) for `J10` and entity-overlap + bidirectional NLI symmetry + temporal-update + disjoint-scope attenuation for `C09`.
  - Neural classifiers `j10.enabled = False` and `c09.enabled = False` remain intentionally gated until out-of-distribution FPR clears `<= 2%` and `DEC-01 >= 0.95`.
- **Web UI (`src/ragnarok/api/static/`):**
  - 100% offline/air-gapped: `DOMPurify`, `Marked`, `Highlight.js`, `KaTeX` (+ 20 `.woff2` fonts), and `Chart.js` are bundled under `src/ragnarok/api/static/vendor/`.
  - **Metrics Dashboard:** 4 KPI cards, 4 segmented sub-tabs (`Retrieval & Multi-Hop`, `Security & RAES`, `Performance & Latency`, `Verification Matrix`), 12 Chart.js charts, and dynamic `GET /api/benchmarks/report` export.

## 3. Repository Layout

```text
RAGnarok/
├── config.toml                  # Runtime configuration (RAES & retrieval settings)
├── corpora/multihop_demo/       # 3-document Project Atlas multi-hop demo corpus
├── docs/                        # Architecture, research collection & JSON artifacts
├── scripts/
│   ├── init_schema.sql          # Core DuckDB DDL
│   ├── migrations/              # RAES EvidenceRegistry migrations
│   ├── setup/                   # Model/benchmark acquisition & DB migration scripts
│   ├── benchmarks/              # Latency, ONNX, and IR benchmark runners
│   ├── calibration/             # Dataset builders, J10/C09 calibrators & diagnostics
│   ├── experiments/             # Exp01-Exp06 reproducible runners
│   └── verification/            # Live gateway & smoke verification scripts
├── src/ragnarok/                # Core application package
└── tests/
    ├── conftest.py              # Shared fixtures & RAGNAROK_FORBID_PROD_DB guard
    ├── unit/                    # Core module unit tests (23 files)
    ├── integration/             # API, browser UI E2E, upload & multi-hop tests (6 files)
    ├── raes/                    # RAES assessors, policy, graph & readiness tests (9 files)
    ├── phases/                  # Phase 2/3/4/6 & Stage C validation gates (31 files)
    ├── evals/                   # Eval runner unit tests
    └── battle/                  # Adversarial & stress tests
```
