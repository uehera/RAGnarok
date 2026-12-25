# RAGnarok Technology Stack

Every component in RAGnarok runs **in-process on CPU** (with optional GPU support) while maintaining strict type safety, deterministic test isolation, and zero external service dependencies.

> [!NOTE]
> **RAES Decision:** `RAES-OPT` is frozen as research work and locked off in production (`raes.locked = true`, `raes.enabled = false` in `config.toml`). Active production runs exclusively on **DuckDB + Tantivy + USearch INT8 + FastEmbed + FlashRank ONNX + 4-Way Guardrails**; legacy `bm25s` and `turbovec` are kept only for isolated RAES research parity.

---

## 1. Runtime & Configuration

| Layer | Technology / Package | Purpose |
|---|---|---|
| **Language Runtime** | Python `>=3.12,<3.13` (`.python-version`) | Core async streaming, pipelines, and native bindings. |
| **Package Manager** | `uv` + `uv_build` (`uv.lock`) | Reproducible environment and CLI entrypoints (`rag`, `ragnarok`, `rag-chat`, `rag-dev`, `rag-ui`). |
| **Config & Secrets** | `pydantic >=2.7.0`, `pydantic-settings >=2.2.0`, `tomllib` | Typed validation of `config.toml` (including `raes.locked` runtime guard) and `.env`. |
| **Logging & Telemetry** | `structlog >=24.1.0` | Structured logging and privacy-safe operational metrics (`/api/metrics`). |

---

## 2. Storage, Ingestion & Chunking

| Component | Package / Floor | Role |
|---|---|---|
| **Relational & Audit DB** | `duckdb >=2.0.0` | Embedded store (`data/db/ragnarok.duckdb`) for documents, parent/child chunks, jobs, schema migrations, guard-verdict cache, and RAES tables. |
| **Document Parsing** | `pymupdf >=2.1`, `pymupdf4llm >=2.1`, stdlib/OOXML | Layout-aware `.pdf` extraction plus `.docx`, `.md`, `.txt`, `.csv`, `.tsv`, `.json`, `.jsonl`, `.html`, and source code files. |
| **Text Splitting** | `langchain-text-splitters >=0.2.0` | Two-stage `markdown_header_recursive` splitting (`parent=2000`, `child=500`, `overlap=50`). |
| **Token Accounting** | `transformers >=4.40.0`, `tiktoken >=0.7.0` | Chunk sizing and `4000`-token smart context budgeting. |

---

## 3. Indexing, Retrieval & Reranking

| Component | Package / Floor | Role |
|---|---|---|
| **Lexical Search (Production)** | `tantivy >=0.27.0` | Disk-backed Rust BM25 index (`en_stem`) with incremental add and single-document deletion (`data/indexes/tantivy/`). |
| **Dense Vector Search (Production)** | `usearch >=2.26.0` | INT8 quantized HNSW cosine index (`vectors.usearch` + `vectors.keymap.json`) with incremental updates. |
| **Legacy Research Indexes** | `bm25s[core] >=0.1.10`, `turbovec >=0.1.0` | Preserved only for isolated `RAES-OPT` research parity (`raes.enabled = true`); excluded from active production checks. |
| **Embeddings** | `fastembed >=0.9.1` (ONNX) | Local `BAAI/bge-small-en-v1.5` (`384`-d) ONNX embeddings. |
| **Reranking & Fusion** | `flashrank >=0.2.10`, `sentence-transformers >=3.0.0` | CPU-optimized `ms-marco-TinyBERT-L-2-v2` reranker + weighted RRF + multi-hop clause fusion. |

---

## 4. LLM Serving & 4-Way Guardrails

| Component | Package / Floor | Role |
|---|---|---|
| **LLM Gateway** | `litellm >=1.40.0`, `groq >=1.7.0` | Streaming + fallback across Groq, Gemini, OpenAI, Anthropic, and local Ollama (`http://localhost:11434`). |
| **4-Way Guardrails** | `onnx >=1.23.2`, `transformers >=4.40.0`, native regex | Input Guard (Tier-1 jailbreak/injection + educational escalation + multi-turn), Document Quarantine (quoted-example masking), Context Guard (SHA-256 cache + surgical line de-fanging), Output Guard (`SpeculativeStreamSanitizer`, canary tripwire, numeric integrity, SHA-256 receipts). |
| **RAES Research Archive** | `src/ragnarok/raes/`, `evidence/`, `gateway/` | Frozen `RAES-OPT` research modules (locked off in production via `raes.locked = true`). |

---

## 5. Web UI, API & CLI

| Layer | Technology / Asset | Purpose |
|---|---|---|
| **Web API** | `fastapi >=0.165.0`, `uvicorn >=0.54.0`, `python-multipart >=0.0.34` | Modular sub-routers (`api/routers/{shared,health,chat,documents,metrics}.py`), SSE streaming, optional API key auth, and startup index sync. |
| **Air-Gapped SPA** | Vanilla HTML/CSS/JS + vendored `DOMPurify`, `Marked`, `Highlight.js`, `KaTeX`, `Chart.js` | Offline-capable UI (`Chat`, `Library`, `Vault`, `Metrics`) with zero CDN dependencies. |
| **CLI & Shells** | `typer >=0.12.0`, `rich >=13.7.0`, `prompt-toolkit >=3.0.0` | Modular CLI (`cli/commands/{interactive,query_chat,corpus,diagnostics}.py`), `rag chat`, and `rag dev` workspace. |

---

## 6. Testing, Benchmarking & Code Quality

| Category | Tools | Purpose |
|---|---|---|
| **Testing** | `pytest >=8.2.0`, `pytest-asyncio >=0.23.0`, `playwright >=1.65.3` | Isolated unit, integration, curated, security, chaos, and browser E2E suites (`RAGNAROK_FORBID_PROD_DB=1`). |
| **System Benchmarks** | `benchmarks/ragnarok_system/` | Isolated 4-pillar production benchmark (20 docs / 25 queries, 4-Way Guardrails TPR/FPR, CPU latency, grounding + optional `--live-e2e`). |
| **Lint & Types** | `ruff >=0.4.0`, `pyright >=1.1.360`, `ty >=1.2.0` | Formatting, lint rules, and static type checks. |
| **Evaluation** | `ragas >=0.4.4`, `deepeval >=1.0.0` | Golden dataset and RAGAS evaluation runners. |

---

## 7. Stack Data Flow

```text
  [ Client ]  Web SPA (DOMPurify / Marked / KaTeX / Chart.js)  |  Typer + Rich + prompt-toolkit
       │
       ▼
  [ Gateway ] FastAPI (api/routers/)  ──►  4-Way Guardrails (RAES locked off)  ──►  LiteLLM (Groq / Gemini / Ollama)
       │                                            ▲
       ▼                                            │
  [ Engine ]  Format Parsers -> TwoStageChunker -> DuckDB (Vault + SHA-256 Cache)
                                              ├──► Tantivy (Rust BM25)
                                              └──► USearch INT8 (HNSW) + FastEmbed (ONNX) + FlashRank (ONNX)
```
