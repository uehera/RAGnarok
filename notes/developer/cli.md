# CLI Reference (`uv run rag`)

RAGnarok provides a unified **Typer + Rich** CLI (`rag` / `ragnarok`) and dev tooling runnable directly through `uv run`.

---

## 1. Core Pipeline & Corpus Commands

| Command | Alias | What It Does |
|---|---|---|
| `uv run rag doctor` | `rag doc` | Runs 6-point diagnostics (Python `3.12`, critical imports, `config.toml`, writable paths, DuckDB schema, and CPU/GPU accelerator). |
| `uv run rag stats` | `rag st` | Displays DuckDB document/chunk counts, quarantine count, and Tantivy / USearch INT8 index readiness and sizes. |
| `uv run rag add <file> [dest]` | `rag a` | Copies a file into `docs/` (or `[dest]`) with `--force` overwrite support before ingestion. |
| `uv run rag ingest <path>` | `rag in` | Parses, screens (Document Guard), chunks, stores in DuckDB, and indexes a file or directory into Tantivy + USearch INT8. |
| `uv run rag reindex` | `rag rx` | Rebuilds Tantivy + USearch INT8 (or legacy indexes if `raes.enabled = true`) from all child chunks in DuckDB. |
| `uv run rag reset` | — | Clears all documents, chunks, indexes, staging/parsed artifacts, and quarantine files (`--yes` skips confirmation). |
| `uv run rag query "<text>"` | `rag q` | Runs full Input Guard, hybrid retrieval, Context Guard, streaming synthesis, Output Guard, and citation resolution. |
| `uv run rag raes` | — | Inspects `[raes]` lock/enabled flags, security mode, classifier gates, and `EvidenceRegistry` table counts. |

---

## 2. Interface Launch Commands

| Command | Alias | What It Launches |
|---|---|---|
| `uv run rag ui` | `rag-ui` / `rag serve` | Starts the FastAPI backend + Web UI at `http://127.0.0.1:8000` (`--host`, `--port`, `--reload`). |
| `uv run rag chat` | `rag-chat` / `rag -c` | Launches the interactive multi-turn **RAG Chat** REPL. |
| `uv run rag dev` | `rag-dev` / `rag -dev` | Launches the interactive **RAG Dev** admin & probe workspace. |

---

## 3. Query Flags (`uv run rag query` / `rag q`)

| Flag | Short | Default | Purpose |
|---|---|---|---|
| `--strategy` | `-s` | `hybrid` | Retrieval strategy: `hybrid`, `dense`, or `lexical` (`bm25`). |
| `--no-rerank` | — | `false` | Skips FlashRank Cross-Encoder reranking. |
| `--budget` | `-b` | `0` | Overrides context token budget (`0` uses `config.toml` default `4000`). |
| `--waterfall` | `-w` | `false` | Prints stage-by-stage retrieval, rerank, context, and generation latencies. |
| `--provenance` | `-p` | `false` | Prints the `[Source N]` parent chunk provenance table. |
| `--self-rag` | — | `false` | Enables Self-RAG gating to skip retrieval on trivial/parametric queries. |
| `--rewrite` | — | `false` | Enables LLM query rewriting prior to retrieval. |
| `--multi-hop` | — | `false` | Enables multi-hop clause decomposition and entity-bridge retrieval. |

**Examples:**
```bash
uv run rag q "How does Tantivy index chunks?" -w -p
uv run rag q "Compare serviceA.json and serviceB.csv" --multi-hop
uv run rag q "USearch INT8 quantization" -s dense --no-rerank
```

---

## 4. Isolated Component Probes (`uv run rag test <probe>`)

All probes can also be invoked with shorthand `uv run rag t <probe>`:

| Command | What It Tests & Explains |
|---|---|
| `uv run rag test parse <file>` | Tests format-specific extraction (`.pdf`, `.docx`, `.md`, `.csv`, `.json`, `.html`, code) without writing to DuckDB. |
| `uv run rag test chunk <file>` | Inspects parent-child chunk boundaries, token counts, and heading breadcrumbs. |
| `uv run rag test embed "<text>"` | Measures FastEmbed ONNX (`BAAI/bge-small-en-v1.5`) 384-d embedding generation and latency. |
| `uv run rag test bm25 "<query>"` | Runs lexical search against Tantivy (`en_stem`) or legacy BM25s and prints top matches. |
| `uv run rag test route "<query>"` | Inspects Self-RAG decision, query rewriting, and document-filter detection. |
| `uv run rag test rerank "<q>" "<p1>" "<p2>"` | Scores candidate passages with FlashRank ONNX (`ms-marco-TinyBERT-L-2-v2`). |
| `uv run rag test context "<query>"` | Runs retrieval + parent expansion + token budgeting without calling the LLM. |
| `uv run rag test guard "<query>"` | Tests Input Guard Tier-1 fast-path and educational-query escalation on a prompt. |
| `uv run rag test pii "<text>"` | Tests `SpeculativeStreamSanitizer` / Output Guard secret and PII redaction. |
| `uv run rag test screening` | Runs Context Security Guard surgical line-level de-fanging checks on synthetic payloads. |
| `uv run rag test auto` | Runs the automated unit + integration `pytest` suite. |
| `uv run rag test eval` | Runs Golden Dataset / RAGAS evaluation (`rag test ragas` is an alias). |

---

## 5. Testing, Linting & System Benchmark Commands

Always set `RAGNAROK_FORBID_PROD_DB=1` when running tests or benchmarks so `data/db/ragnarok.duckdb` is never modified:

```bash
# Run core unit & integration test suites
RAGNAROK_FORBID_PROD_DB=1 uv run pytest -q tests/unit/test_cli.py tests/unit/test_config.py tests/unit/test_guardrails.py tests/integration/test_api.py

# Run lint & static type checks
uv run ruff check src/ tests/ benchmarks/
uv run ty check src/

# Run deterministic 4-pillar RAGnarok system benchmark (20 docs, 25 queries, 0 LLM cost)
RAGNAROK_FORBID_PROD_DB=1 uv run python benchmarks/ragnarok_system/run_benchmark.py

# Include live LLM end-to-end Pillar 4B evaluation (Faithfulness, E2E ASR, Over-Refusal)
RAGNAROK_FORBID_PROD_DB=1 uv run python benchmarks/ragnarok_system/run_benchmark.py --live-e2e
```
