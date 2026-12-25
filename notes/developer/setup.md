# RAGnarok Setup & Quick Start Guide

RAGnarok runs **100% locally in-process** on CPU—no Docker, PostgreSQL, or external vector database server is required. Storage, lexical search, dense vectors, embeddings, reranking, and **4-Way Guardrails** all run inside a single `uv`-managed Python `3.12` environment:

- **Database:** Embedded **DuckDB** (`data/db/ragnarok.duckdb`)
- **Search Indexes:** **Tantivy** (Rust BM25) + **USearch INT8** (quantized HNSW)
- **Local Models:** `FastEmbed` ONNX (`BAAI/bge-small-en-v1.5`, 384-d) + `FlashRank` ONNX (`ms-marco-TinyBERT-L-2-v2`)
- **Security:** **4-Way Guardrails** enabled by default (`raes.locked = true`, `raes.enabled = false` in `config.toml`)

---

## 1. Prerequisites

- **Operating System:** Linux, macOS, or Windows (WSL2 recommended on Windows)
- **Python:** `>= 3.12, < 3.13` (installed automatically if using `uv`)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **Memory & Disk:**
  - **RAM:** `8 GB` minimum recommended (`~1.5 GB` RSS when local embedding and reranker models are loaded)
  - **Disk:** `~2 GB` free space for `.venv`, cached ONNX models, DuckDB, and indexes
- **LLM Provider (choose one):**
  - **Cloud API:** `GROQ_API_KEY` (default in `config.toml`), `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`
  - **Local Offline LLM:** [Ollama](https://ollama.com/) running locally on `http://localhost:11434`

---

## 2. Installation

Clone the repository and install all runtime dependencies into `.venv/`:

```bash
git clone https://github.com/uehera/RAGnarok.git
cd RAGnarok

# Install Python 3.12 and runtime dependencies
uv sync
```

If you plan to run tests, linters, or browser E2E checks, include the `dev` dependency group:

```bash
uv sync --group dev
```

*(Optional)* Activate `.venv` directly if you prefer calling `rag` instead of `uv run rag`:

```bash
source .venv/bin/activate
```

---

## 3. Configuration (`.env` and `config.toml`)

### 3.1 Secrets & Environment Variables (`.env`)
Copy the template file and fill in at least one LLM provider credential:

```bash
cp .env.example .env
```

Key variables in `.env`:

| Variable | Purpose | Default / Example |
|---|---|---|
| `RAGNAROK_DB_PATH` | Embedded DuckDB file path | `data/db/ragnarok.duckdb` |
| `GROQ_API_KEY` | Groq API key (default provider in `config.toml`) | `gsk_...` |
| `GEMINI_API_KEY` | Google Gemini API key | `AIza...` |
| `OPENAI_API_KEY` | OpenAI API key | `sk-...` |
| `ANTHROPIC_API_KEY` | Anthropic API key | `sk-ant-...` |
| `OLLAMA_API_BASE` | Local Ollama endpoint (optional offline fallback) | `http://localhost:11434` |

> [!IMPORTANT]
> Never commit `.env` or real API keys. `.env` is already excluded in `.gitignore`.

### 3.2 Runtime Settings (`config.toml`)
Default production settings in `config.toml` are pre-tuned for CPU-first local execution:
- **`[indexing]`:** `backend = "tantivy_usearch"`, `usearch_dtype = "i8"`
- **`[reranking]`:** `enabled = true`, `model = "ms-marco-TinyBERT-L-2-v2"`
- **`[generation]`:** Configure `model` (e.g., `groq/openai/gpt-oss-20b`, `gemini/gemini-2.5-flash`, or `ollama_chat/<model>`) and `timeout_seconds`
- **`[guardrails]`:** Enables all 4 security layers (`Input`, `Document`, `Context`, `Output`)
- **`[raes]`:** `locked = true` and `enabled = false` (keeps frozen RAES-OPT research codepaths disabled in production)

---

## 4. Initialization Order (Scripts & Setup Commands)

Run these commands in order the first time you set up RAGnarok:

```bash
# Step 1: Verify Python version, critical imports, directories, and DuckDB schema
uv run rag doctor

# Step 2 (Optional): Run the standalone setup verifier
.venv/bin/python scripts/setup/verify_setup.py

# Step 3 (Optional): Pre-download local ONNX embedding & reranker models to avoid cold-start wait
.venv/bin/python scripts/setup/download_models.py
```

`rag doctor` automatically creates required runtime directories (`data/db`, `data/staging`, `data/raw`, `data/parsed`, `data/quarantine`, `data/indexes/tantivy`, `data/indexes/usearch`, `models`) and initializes DuckDB from `scripts/init_schema.sql` if not yet created.

---

## 5. First Run & Verification

Once the environment is initialized, ingest a sample corpus, verify index health, and run a test query:

```bash
# 1. Ingest documents (supports .pdf, .docx, .md, .txt, .csv, .tsv, .json, .jsonl, .html, code files)
uv run rag ingest corpora/multihop_demo/

# 2. Verify document count, chunks, quarantine status, and Tantivy + USearch INT8 indexes
uv run rag stats

# 3. Run a grounded CLI query with multi-hop enabled
uv run rag query "What is Project Atlas?" --multi-hop
```

### Optional Verification Checks (Isolated from Production DB)
Run the unit tests or the deterministic 4-pillar system benchmark without touching `data/db/ragnarok.duckdb`:

```bash
# Run core unit & integration tests
RAGNAROK_FORBID_PROD_DB=1 .venv/bin/pytest -q tests/unit/test_cli.py tests/unit/test_config.py tests/unit/test_guardrails.py

# Run deterministic 25-query system benchmark (~35s, 0 LLM cost)
RAGNAROK_FORBID_PROD_DB=1 .venv/bin/python benchmarks/ragnarok_system/run_benchmark.py
```

---

## 6. Launch Commands for Interfaces

RAGnarok provides three interactive interfaces sharing the same core pipeline and security boundaries:

| Interface | Command (with `uv`) | Direct Alias (when `.venv` active) | Access / Purpose |
|---|---|---|---|
| **Web UI + REST API** | `uv run rag ui` | `rag-ui` / `rag serve` | Opens FastAPI + Web UI at `http://127.0.0.1:8000` (`--port` to customize) |
| **Terminal Chat REPL** | `uv run rag chat` | `rag-chat` / `rag -c` | Multi-turn Q&A with `/sources`, `/strategy`, `/rerank`, `/multihop`, `/status` |
| **Developer Admin Deck** | `uv run rag dev` | `rag-dev` / `rag -dev` | Interactive ingestion, diagnostics, and isolated component probes |

---

## 7. Troubleshooting

### DuckDB Single-Writer Lock Error
- **Symptom:** `IO Error: Could not set lock on file "data/db/ragnarok.duckdb"`
- **Cause:** DuckDB allows one writer process at a time. Running `rag ingest` or `rag reindex` while `rag ui` is running will hit the file lock.
- **Fix:** Stop `rag ui` before running CLI write commands, or upload/delete documents directly inside the Web UI **Library** tab.

### `PermissionError` on Production DB During Tests/Benchmarks
- **Symptom:** `PermissionError` mentioning `RAGNAROK_FORBID_PROD_DB=1`.
- **Cause:** Safety guard preventing test/benchmark scripts from accidentally writing to `data/db/ragnarok.duckdb`.
- **Fix:** Keep `RAGNAROK_FORBID_PROD_DB=1` set for tests/benchmarks (they use isolated temporary DBs), and leave it unset for normal `rag ui` / `rag chat` / `rag ingest` usage.

### DuckDB and Search Indexes Out of Sync
- **Symptom:** `rag stats` shows documents in DuckDB, but Tantivy/USearch reports `NOT READY` or mismatched chunk counts.
- **Fix:** Run `uv run rag reindex` (or click **Rebuild Indexes** in the Web UI; `rag ui` also runs automatic startup sync).

### Missing or Invalid LLM Provider Key
- **Symptom:** `Provider error` or `No LLM provider key configured` in Web UI / CLI.
- **Fix:** Confirm the API key matching `[generation].model` in `config.toml` is set in `.env` (for example, `GROQ_API_KEY` for `groq/...` or `GEMINI_API_KEY` for `gemini/...`), or start local Ollama and set `OLLAMA_API_BASE` in `.env`.

### Port `8000` Already in Use
- **Symptom:** `Address already in use` when starting `rag ui`.
- **Fix:** Launch on a different port: `uv run rag ui --port 8080`.

### Slow First Query
- **Cause:** First run downloads and warms up `FastEmbed` and `FlashRank` ONNX models into `models/` and local cache.
- **Fix:** Subsequent queries run warm (`~100 ms` pre-generation on CPU), or pre-warm via `scripts/setup/download_models.py`.
