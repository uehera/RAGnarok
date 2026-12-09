# RAGnarok Technology Stack

Every component in RAGnarok is selected to support **in-process execution on commodity CPU hardware** while preserving strict type safety, deterministic testing, and zero external service dependencies.

---

## 1. Runtime & Package Management

| Layer | Technology / Constraint | Purpose in RAGnarok |
|---|---|---|
| **Language Runtime** | Python `>=3.12,<3.13` (`.python-version`) | Core application, async streaming, and scientific/ML bindings. |
| **Package & Env Manager** | `uv` + `uv_build` (`>=0.12.18,<0.13.0`) | Reproducible dependency resolution (`uv.lock`), fast virtualenv management, and CLI script entrypoints (`rag`, `ragnarok`). |
| **Configuration & Secrets** | `pydantic >=2.7.0`, `pydantic-settings >=2.2.0`, `tomllib` | Typed validation of `config.toml` and `.env` secrets with repo-root path resolution. |
| **Structured Logging** | `structlog >=24.1.0` | Structured event logging across ingestion, retrieval, RAES governance, gateway, and API routes. |

---

## 2. Storage, Ingestion & Chunking

| Component | Package / Version Floor | Role & Configuration Defaults |
|---|---|---|
| **Relational & Audit Store** | `duckdb >=2.0.0` | Embedded analytical/relational store (`data/db/ragnarok.duckdb`) for documents, parent/child chunks, processing jobs, and RAES `EvidenceRegistry` audit tables. |
| **PDF & Document Parsing** | `pymupdf >=2.1`, `pymupdf4llm >=2.1` | Layout-aware PDF-to-Markdown extraction; `.md` and `.txt` files read directly as UTF-8. |
| **Text Splitting** | `langchain-text-splitters >=0.2.0` | Two-stage `markdown_header_recursive` splitting (`parent_target_size=2000`, `child_target_size=500`, `child_overlap=50`). |
| **Token Accounting** | `transformers >=4.40.0` (`AutoTokenizer`), `tiktoken >=0.7.0` | Primary and fallback token counters for chunk sizing and `max_tokens=4000` context budgeting. |

---

## 3. Indexing, Retrieval & Reranking

| Component | Package / Version Floor | Role & Configuration Defaults |
|---|---|---|
| **Lexical Search** | `bm25s[core] >=0.1.10` | Sparse CSC inverted BM25 index (`method="lucene"`, lowercase, `en_plus` stopwords, English Snowball stemming) persisted under `data/indexes/bm25/`. |
| **Dense Vector Search** | `turbovec >=0.1.0` | In-process `IdMapIndex` (`bit_width=4`, cosine similarity) with bidirectional UUID-to-`uint64` handle mapping (`VectorIdMap`) persisted under `data/indexes/dense/`. |
| **Dense Embeddings** | `fastembed >=0.9.1` (ONNX) | Default local ONNX embedder (`BAAI/bge-small-en-v1.5`, `384`-d, `batch_size=100`) avoiding PyTorch runtime startup overhead. |
| **Cross-Encoder Reranking** | `flashrank >=0.2.10`, `sentence-transformers >=3.0.0` | CPU-optimized ONNX `FlashRank` cross-encoder (`ms-marco-MiniLM-L-12-v2`, `top_n=15` → `top_k=10`) with score caching. |
| **Hybrid Fusion** | Native Python (`HybridFusionService`) | Reciprocal Rank Fusion (`k=60`) and multi-hop bridge/temporal clause fusion (`run_multihop_search()`). |

---

## 4. LLM Serving, Guardrails & RAES

| Component | Package / Version Floor | Role & Configuration Defaults |
|---|---|---|
| **Unified LLM Gateway** | `litellm >=1.40.0`, `groq >=1.7.0` | Async token streaming and multi-model fallback across cloud providers (Groq, OpenAI, Anthropic, Gemini) and local runners (Ollama, vLLM). Default model: `groq/qwen/qwen3.8-27b` with fallback chain `groq/openai/gpt-oss-120b` → `groq/openai/gpt-oss-20b`. |
| **Guardrail Classifiers** | `onnx >=1.23.2`, `transformers >=4.40.0`, `litellm` | Tier 1 deterministic regex/control-byte fast-path (`<1ms`), Tier 2 semantic/topical guard, `DocumentSecurityGuard`, single-pass `OutputGuard` regex secret/PII redactor, and optional DeBERTa NLI/injection models (`ProtectAI/deberta-v3-base-prompt-injection-v2`, `cross-encoder/nli-deberta-v3-base`). |
| **RAES Governance** | Native Python (`src/ragnarok/raes/`, `evidence/`, `gateway/`) | Pre-generation evidence assessors (`PRA`, `IRA`, `InRA`, `CRA`), `RiskCalibrator`, `SecurityEligibilityPolicy`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, and `UniversalGenerationGateway`. |

---

## 5. Web API, Offline UI & Terminal Interfaces

| Layer | Technology / Asset | Purpose |
|---|---|---|
| **Web Framework & ASGI** | `fastapi >=0.165.0`, `uvicorn >=0.54.0`, `python-multipart >=0.0.34` | REST & SSE streaming API (`/api/*`), optional `hmac.compare_digest` API key auth, security headers, and static SPA serving. |
| **Vendored Frontend Assets** | Vanilla HTML/CSS/JS + local `static/vendor/` (`purify.min.js`, `marked.min.js`, `highlight.min.js`, `github-dark.min.css`, `katex/` + 20 `.woff2` fonts, `chart.umd.min.js`) | Zero-CDN air-gapped UI with XSS sanitization (`DOMPurify`), Markdown/code/LaTeX rendering, and 12 interactive benchmark charts. |
| **CLI & Dual REPLs** | `typer >=0.12.0`, `rich >=13.7.0`, `prompt-toolkit >=3.0.0`, `textual >=0.60.0` | `rag`/`ragnarok` developer CLI deck, Rich tables/panels/progress bars, and interactive `RAG Chat` / `RAG Dev` REPLs with persistent history & completion. |

---

## 6. Quality Assurance, Evaluation & Tooling

| Category | Tools (`pyproject.toml`) | Role |
|---|---|---|
| **Testing & Browser E2E** | `pytest >=8.2.0`, `pytest-asyncio >=0.23.0`, `playwright >=1.65.3` | Unit, integration, RAES, chaos, Pipeline Health (`-m pipeline_health`), and live headless Chromium E2E tests (`RAGNAROK_FORBID_PROD_DB=1`). |
| **Linting & Type Checking** | `ruff >=0.4.0`, `pyright >=1.1.360`, `ty >=1.2.0` | Python 3.12 lint rules (`E, F, I, N, W, UP, B, A, C4, SIM, TID`, line length `100`) and static type verification. |
| **Evaluation Frameworks** | `ragas >=0.4.4`, `deepeval >=1.0.0` | Golden dataset and 4-metric RAGAS evaluation (`context_precision >= 0.85`, `context_recall >= 0.85`, `faithfulness >= 0.90`, `answer_relevancy >= 0.85`). |

---

## 7. Stack Dependency Flow

```text
  [ Client ]  Web SPA (DOMPurify / Marked / Chart.js / KaTeX)  |  Typer + Rich + prompt-toolkit
       │
       ▼
  [ Gateway ] FastAPI + Uvicorn  ──►  UniversalGenerationGateway  ──►  LiteLLM / Groq
       │                                      ▲
       ▼                                      │
  [ Engine ]  PyMuPDF4LLM -> TwoStageChunker -> DuckDB + EvidenceRegistry + RAES
                                              │
                                              ├──► BM25s (Sparse CSC)
                                              └──► TurboVec (IdMapIndex) + FastEmbed (ONNX) + FlashRank (ONNX)
```
