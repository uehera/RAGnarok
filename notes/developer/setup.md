# Developer Setup & Environment Verification Guide

RAGnarok runs completely **in-process** on commodity CPU hardware—no Docker containers, PostgreSQL servers, or external vector database daemons are required. Everything from **DuckDB** storage and **BM25s** lexical indexing to **TurboVec** dense search and **FastEmbed/FlashRank** ONNX inference executes inside a single `uv`-managed Python `3.12` virtual environment.

---

## 1. Prerequisites

| Requirement | Specification | Notes |
|---|---|---|
| **Python** | `>=3.12,<3.13` (pinned in `.python-version`) | Automatically downloaded and managed by `uv` if not already installed. |
| **Package Manager** | `uv` | Fast Rust-based Python environment and lockfile manager (`uv.lock`). |
| **Git** | Standard Git CLI | Required to clone the repository. |
| **LLM Provider Key or Local Server** | `GROQ_API_KEY` (default) or OpenAI / Anthropic / Gemini / Ollama / vLLM | Retrieval, indexing, and offline tests run without API keys; live answer synthesis requires a configured provider. |
| **Browser Binary (Optional)** | Chromium via Playwright | Only needed if running live Browser UI E2E tests. |

---

## 2. Step-by-Step Setup: Linux & WSL2 (Bash)

### Step 1: Install `uv` (if not installed)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Restart your shell (or source your shell profile) and confirm `uv --version` works.

### Step 2: Clone and Enter the Repository
```bash
git clone https://github.com/uehera/RAGnarok.git
cd RAGnarok
```

### Step 3: Create the Virtual Environment & Install Dependencies
```bash
uv sync
```
`uv sync` reads `pyproject.toml` and `uv.lock`, provisions Python `3.12` if needed, creates `.venv/`, installs all runtime and dev dependencies, and registers the `rag` and `ragnarok` CLI entrypoints.

### Step 4: Configure `.env`
Copy the template environment file and add your LLM provider key(s):
```bash
cp .env.example .env
```
Open `.env` in your editor and configure the fields you need:
- `RAGNAROK_DB_PATH="data/db/ragnarok.duckdb"` — embedded DuckDB database path (default works out of the box).
- `GROQ_API_KEY="..."` — used by the default generation model (`groq/qwen/qwen3.8-27b`) and fallback chain in `config.toml`.
- Optional cloud keys: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`.
- Optional local LLM endpoints: `OLLAMA_API_BASE="http://localhost:11434"`, `VLLM_API_BASE="http://localhost:8000/v1"`.
- Optional API protection: set `RAGNAROK_API_KEY` (and `require_auth = true` under `[api]` in `config.toml` if exposing the FastAPI server beyond localhost).

---

## 3. Step-by-Step Setup: Windows (Git Bash / Bash)

RAGnarok resolves all paths cross-platform using `pathlib.Path` and `resolve_repo_path()`, so Git Bash on Windows follows the exact same `uv` workflow with minor path/shell notes.

### Step 1: Install `uv` in Git Bash (or PowerShell)
In **Git Bash**:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
*(Alternatively, in PowerShell: `irm https://astral.sh/uv/install.ps1 | iex`, then reopen Git Bash so `uv` is on `PATH`.)*

### Step 2: Clone, Sync, and Configure `.env`
```bash
git clone https://github.com/uehera/RAGnarok.git
cd RAGnarok
uv sync
cp .env.example .env
```
Edit `.env` with your `GROQ_API_KEY` (or local Ollama/vLLM endpoint).

### Windows-Specific Notes (Bash)
- **Single-Writer DuckDB Lock:** DuckDB locks `data/db/ragnarok.duckdb` per writer process on Windows and Linux. Avoid running `rag ui` and `rag ingest` simultaneously against the same database file; stop the UI server before running CLI write operations, or upload documents directly inside the UI **Library** tab.
- **Symlink / Hardlink Warnings:** If `uv` prints a hardlink fallback warning on Windows filesystems, it is harmless; you can silence it with `export UV_LINK_MODE=copy`.

---

## 4. Key Configuration Files

| File | Purpose | What to Customize |
|---|---|---|
| **`.env`** | Secrets & runtime endpoints (git-ignored) | API keys (`GROQ_API_KEY`, etc.), `RAGNAROK_DB_PATH`, `OLLAMA_API_BASE`, `RAGNAROK_API_KEY`. |
| **`config.toml`** | Pipeline & model configuration | Generation model/fallbacks, chunk sizes (`2000`/`500`/`50`), reranking (`top_n=15`, `top_k=10`), guardrails, and RAES mode (`normal`/`restricted`/`fail_closed`). |

> **Important Governance Defaults (`config.toml` & RAES):**
> `raes.enabled = true` and `allow_fallback_on_error = false` are enabled by default. Neural classifier gates `j10.enabled` and `c09.enabled` remain `false` unless explicitly calibrated and enabled.

---

## 5. Initialize Corpus & Indexes (First Run)

RAGnarok initializes the DuckDB schema and search indexes automatically the first time you ingest documents. You can test initialization immediately with the bundled multi-hop demo corpus (`corpora/multihop_demo/`):

```bash
# 1. Verify CLI entrypoint and version
uv run rag --version

# 2. Run 6-point environment, dependency, config, filesystem, DuckDB, and hardware checks
uv run rag doctor

# 3. Ingest the sample multi-hop corpus into DuckDB + BM25s + TurboVec
uv run rag ingest corpora/multihop_demo/

# 4. Inspect stored documents, chunks, and index readiness
uv run rag stats
```

If you ever update documents directly or need to rebuild search indexes from DuckDB:
```bash
uv run rag reindex
```

---

## 6. Test & Verify Everything Is Working

Run the verification checks below to confirm your installation, database isolation, pipeline health, and interfaces are operational.

### 6.1 Environment & Governance Diagnostics
```bash
# Confirm Python 3.12, 13 critical imports, config.toml, writable data/ dirs, and DuckDB connectivity
uv run rag doctor

# Confirm RAES governance gates and EvidenceRegistry status
uv run rag raes
```
**Expected outcome:** `rag doctor` reports `Setup status: READY` (or `OK` across all 6 checks) and `rag raes` displays `enabled=True · mode=normal`, `allow_fallback_on_error=False`, and `j10.enabled=False · c09.enabled=False`.

### 6.2 Fast Pipeline Health & API Smoke Verification
All tests enforce `RAGNAROK_FORBID_PROD_DB=1` via `tests/conftest.py` so your production `data/db/ragnarok.duckdb` is never touched.

```bash
# Run the end-to-end Workflow & Pipeline Health Inspection Suite (6 tests, ~15-20s)
uv run pytest -m pipeline_health -v

# Verify code formatting / lint rules
uv run ruff check src/ tests/
```
**Expected outcome:** `6 passed` with zero failures, confirming ingestion → DuckDB → BM25s/TurboVec → hybrid retrieval → RAES → gateway snapshot verification → guardrails → API/CLI parity.

### 6.3 Full Regression Suite (Optional Deep Check)
```bash
# Run the complete unit, integration, RAES, phase, eval, and browser UI E2E suite
uv run pytest -q
```
*(If running Playwright browser E2E tests for the first time on a fresh machine, install Chromium once via `uv run playwright install chromium`.)*

### 6.4 Interactive Surface Smoke Check
1. **CLI Query:**
   ```bash
   uv run rag query "What is Project Atlas?" --multi-hop
   ```
2. **Terminal REPLs:**
   - Start **RAG Chat**: `uv run rag -c` (type `/status`, ask a question, type `/source 1`, and exit with `:q` or `/exit`).
   - Start **RAG Dev**: `uv run rag dev` (run `stats`, `raes`, and `exit`).
3. **Web UI:**
   ```bash
   uv run rag ui
   ```
   Open `http://127.0.0.1:8000` in your browser (and verify `http://127.0.0.1:8000/api/health` returns `{"status":"ok","service":"ragnarok-api","version":"1.0.0"}`).

---

## 7. Common Setup Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `Refusing to open protected DuckDB path in isolated/test mode` | `RAGNAROK_FORBID_PROD_DB=1` is exported in your shell while running CLI commands. | Run `unset RAGNAROK_FORBID_PROD_DB` before running live `rag` CLI commands (`pytest` enables it automatically per session). |
| `Conflicting lock on file data/db/ragnarok.duckdb` | Another RAGnarok process (`rag ui` or another shell) has DuckDB open. | Stop the other process before running CLI writes, or use the running Web UI **Library** tab for uploads. |
| `Upstream generation provider unavailable` | Missing or invalid `GROQ_API_KEY` (or offline environment without Ollama/vLLM). | Verify `GROQ_API_KEY` in `.env` or configure a local model endpoint in `config.toml` and `.env`. |
| `uv: command not found` after install | Shell `PATH` has not reloaded `~/.local/bin`. | Restart your terminal or run `export PATH="$HOME/.local/bin:$PATH"`. |
