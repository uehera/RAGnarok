# Setup & Quick Start

RAGnarok runs **100% locally in-process** on CPU (no Docker, PostgreSQL, or external vector DB required). Storage, lexical search, dense vectors, embeddings, and reranking all run inside a single `uv`-managed Python `3.12` environment:

- **Database:** Embedded **DuckDB** (`data/db/ragnarok.duckdb`)
- **Search Indexes:** **Tantivy** (Rust BM25) + **USearch INT8** (quantized HNSW)
- **Models:** `FastEmbed` ONNX (`BAAI/bge-small-en-v1.5`, 384-d) + `FlashRank` ONNX (`ms-marco-MiniLM-L-12-v2`)
- **Security:** 4-Way Guardrails enabled by default in Fast Mode (`raes.enabled = false` in `config.toml`)

---

## 1. Prerequisites

- **Python `>=3.12,<3.13`** (managed automatically by `uv`)
- **[`uv`](https://docs.astral.sh/uv/)** package manager
- **LLM Provider:** `GROQ_API_KEY` (default), `GEMINI_API_KEY`, `OPENAI_API_KEY`, or local **Ollama** (`http://localhost:11434`)

---

## 2. Install & Configure

```bash
git clone https://github.com/uehera/RAGnarok.git
cd RAGnarok

# Install Python 3.12 + all dependencies into .venv/
uv sync

# Create your local secrets file
cp .env.example .env
```

Edit `.env` and add your API key (e.g., `GROQ_API_KEY="..."`) or local Ollama base URL (`OLLAMA_API_BASE="http://localhost:11434"`).

---

## 3. First Run & Verification

```bash
# 1. Check environment, dependencies, and DuckDB readiness
uv run rag doctor

# 2. Ingest documents (supports .pdf, .md, .txt, .docx, .csv, .json, .html, and code files)
uv run rag ingest corpora/multihop_demo/

# 3. Check stored documents, chunks, and Tantivy / USearch INT8 indexes
uv run rag stats

# 4. Run a grounded query
uv run rag query "What is Project Atlas?" --multi-hop
```

### Launch the Interfaces
- **Web UI:** `uv run rag ui` → open `http://127.0.0.1:8000`
- **Terminal Chat:** `uv run rag chat` (or `rag -c`)
- **Developer Shell:** `uv run rag dev` (or `rag -dev`)

> **Tip (DuckDB Single-Writer Lock):** Stop `rag ui` before running CLI write commands (`rag ingest`, `rag reindex`), or upload files directly from the Web UI **Library** tab. On startup, `rag ui` automatically checks DuckDB ↔ Tantivy/USearch sync and heals any mismatch.
