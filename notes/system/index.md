# RAGnarok System Documentation Index

Complete technical reference for the **RAGnarok** engine—covering overall system topology, technology choices, the decoupled Write and Read pipelines, multi-surface guardrails, the FastAPI service, and empirical project benchmarks.

---

## 1. Documentation Map

| Order | Document | Primary Scope | Key Components Covered |
| :---: |---|---|---|
| **01** | [`architecture.md`](./architecture.md) | System Topology & Dataflow | Decoupled Write/Read paths, zero-daemon design, package layout, cross-surface runtime flow |
| **02** | [`tech_stack.md`](./tech_stack.md) | Runtime & Dependencies | Python 3.12, `uv`, DuckDB, `bm25s`, TurboVec, FastEmbed, FlashRank, LiteLLM, FastAPI, Typer/Rich, QA tooling |
| **03** | [`ingestion.md`](./ingestion.md) | Write Path (Ingestion) | `StagingService` (SHA-256 dedup), `DocumentParser` (`PyMuPDF4LLM`), `TwoStageChunker` (`2000`/`500`/`50`), `DocumentSecurityGuard` quarantine |
| **04** | [`storage_index.md`](./storage_index.md) | Storage Triad & Indexing | Embedded DuckDB vault, `EvidenceRegistry`, `4096`-entry LRU caches, `BM25s`, `TurboVec`, `ReindexService`, atomic `manifest.json` swaps |
| **05** | [`retrieval.md`](./retrieval.md) | Read Path (Search & Rerank) | `SelfRagGate`, `QueryRewriter`, `HybridFusionService` (RRF $k=60$), `run_multihop_search()`, `FlashRankCrossEncoder` |
| **06** | [`context.md`](./context.md) | Context Assembly & RAES | `ParentContextExpander`, `ContextSecurityGuard`, `RaesPipeline` (`PRA`/`IRA`/`InRA`/`CRA`, policy, graph, optimizer), `TokenBudgetEngine`, `ContextFormatter` |
| **07** | [`generation.md`](./generation.md) | Gateway, Streaming & Citations | `UniversalGenerationGateway`, `LiteLLM` fallback chain, `64`-char `SpeculativeStreamSanitizer`, `OutputGuard`, `resolve_citations()` |
| **08** | [`guardrails.md`](./guardrails.md) | Multi-Surface Security | Shared de-obfuscation, `InputGuard` (Tier 1 & 2), quarantine perimeter, in-flight screening, output redaction, browser XSS defense |
| **09** | [`api.md`](./api.md) | Web API & HTTP Security | FastAPI factory, `hmac.compare_digest` auth, CORS, security headers, 11 `/api/*` endpoints, `50 MiB` upload bounds, SSE streaming |
| **10** | [`benchmarks.md`](./benchmarks.md) | Project Benchmarks | 5-layer verification matrix: SciFact, NFCorpus, RGB, RAGAS, P6.2 Groq adjudication, BIPIA, Stage 3 gates, P6.5 speedups, MultiHop-RAG |

---

## 2. Pipeline-to-Document Navigation

```text
  [ Architecture & Stack ]
     ├── architecture.md  (End-to-end topology, package map, sequence flow)
     └── tech_stack.md    (Dependencies, models, vendored UI assets, QA stack)

  [ Write Path: Document -> Searchable Vault ]
     ├── ingestion.md     (Staging -> PyMuPDF4LLM -> TwoStageChunker -> Quarantine)
     └── storage_index.md (DuckDB + EvidenceRegistry + BM25s + TurboVec + ReindexService)

  [ Read Path: Query -> Verified Answer ]
     ├── retrieval.md     (Self-RAG -> BM25s + TurboVec + RRF -> Multi-Hop -> FlashRank)
     ├── context.md       (Parent Expansion -> ContextGuard -> RAES -> Token Budget -> [Source N])
     └── generation.md    (UniversalGenerationGateway -> LiteLLM -> Stream Sanitizer -> Citations)

  [ Cross-Cutting Security, Serving & Verification ]
     ├── guardrails.md    (5-surface defense-in-depth security model)
     ├── api.md           (FastAPI endpoints, Pydantic bounds, auth, SSE & error mapping)
     └── benchmarks.md    (Empirical IR, faithfulness, security & latency scorecard)
```

---

## 3. Recommended Reading Paths

- **New Engineer Onboarding:** Start with [`architecture.md`](./architecture.md) and [`tech_stack.md`](./tech_stack.md), then trace [`ingestion.md`](./ingestion.md) → [`storage_index.md`](./storage_index.md) → [`retrieval.md`](./retrieval.md) → [`context.md`](./context.md) → [`generation.md`](./generation.md).
- **Security & Governance Review:** Read [`guardrails.md`](./guardrails.md), the RAES sections of [`context.md`](./context.md) and [`generation.md`](./generation.md), and Layer D of [`benchmarks.md`](./benchmarks.md).
- **API & Integration Consumers:** Read [`api.md`](./api.md) alongside [`architecture.md`](./architecture.md).
