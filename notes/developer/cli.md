# Developer CLI Command Reference (`uv run rag`)

RAGnarok exposes a unified **Typer + Rich** Developer CLI Admin Deck registered under both `rag` and `ragnarok` in `pyproject.toml`. Every independent operation—single-shot queries, multi-hop retrieval, document ingestion, index rebuilding, RAES governance inspection, diagnostics, Web UI serving, and modular component probing—can be invoked directly from your terminal via `uv run rag <command>` (or `uv run ragnarok <command>`).

---

## 1. Global Entrypoint & Options

```bash
# Show help and command categories
uv run rag --help

# Print installed version
uv run rag --version
uv run rag -V

# Launch interactive shells directly from root flags
uv run rag -c          # Launch RAG Chat (conversational REPL)
uv run rag -dev        # Launch RAG Dev (developer workspace REPL)
```

---

## 2. Top-Level Command Reference

| Category | Command | Shorthand Alias | Description |
|---|---|---|---|
| **Pipeline Operations** | `rag query "<text>"` | `rag q` | Execute full retrieval, RAES governance, and live streaming synthesis for a single query. |
| **Pipeline Operations** | `rag add <file> [dest]` | `rag a` | Copy/stage an external file into `docs/` (or custom directory) prior to ingestion. |
| **Pipeline Operations** | `rag ingest <path>` | `rag in` | Ingest a file or directory into DuckDB with deduplication, quarantine, and auto-indexing. |
| **Pipeline Operations** | `rag reindex` | `rag rx` | Rebuild BM25s and TurboVec indexes directly from stored DuckDB child chunks. |
| **Diagnostics** | `rag stats` | `rag st` | Display database record counts, quarantine count, and index disk readiness. |
| **Diagnostics** | `rag raes` | — | Inspect RAES Evidence Governance, safeguard gates (`j10`/`c09`), and `EvidenceRegistry` status. |
| **Diagnostics** | `rag doctor` | `rag doc` | Run 6-point environment, dependency, config, filesystem, DuckDB, and hardware checks. |
| **Interactive Environments** | `rag chat` | `rag c` | Launch the interactive **RAG Chat** conversational REPL. |
| **Interactive Environments** | `rag dev` | `rag d` | Launch the interactive **RAG Dev** developer workspace REPL. |
| **Interactive Environments** | `rag ui` | `rag serve` | Launch the FastAPI server and Web UI (`http://127.0.0.1:8000`). |
| **Component Probes** | `rag test <probe>` | `rag t <probe>` | Run isolated subsystem probes (`parse`, `chunk`, `embed`, `bm25`, `route`, `rerank`, `context`, `guard`, `pii`, `screening`, `auto`, `eval`, `ragas`). |

---

## 3. Running Independent Queries (`rag query` / `rag q`)

`rag query` runs the complete guarded Read Path for a single prompt and exits cleanly—ideal for one-off checks, benchmarking flags, or shell automation.

### 3.1 Supported Options

| Flag | Short | Default | Description |
|---|---|---|---|
| `--strategy` | `-s` | `hybrid` | Retrieval modality: `hybrid`, `dense`, or `lexical` (`bm25`). |
| `--no-rerank` | — | `false` | Disable FlashRank Cross-Encoder reranking (`ms-marco-MiniLM-L-12-v2`). |
| `--budget` | `-b` | `0` | Override context token budget (`0` uses `config.toml` `max_tokens = 4000`). |
| `--waterfall` | `-w` | `false` | Render stage-by-stage latency waterfall breakdown. |
| `--provenance` | `-p` | `false` | Render `[Source N]` provenance table with filenames, sections, and chunk IDs. |
| `--self-rag` | — | `false` | Enable Self-RAG gate to skip retrieval for purely parametric queries. |
| `--rewrite` | — | `false` | Enable pre-retrieval LLM query rewriting. |
| `--multi-hop` | — | `false` | Enable two-hop clause decomposition + entity/temporal bridge retrieval. |

### 3.2 Practical Query Examples

```bash
# 1. Standard hybrid + reranked query
uv run rag query "How does RAGnarok handle parent-child chunking?"

# 2. Shorthand alias with latency waterfall and provenance table
uv run rag q "Explain UniversalGenerationGateway snapshot hashes" -w -p

# 3. Multi-hop cross-document query (e.g., against corpora/multihop_demo/)
uv run rag query "Which engineer led Project Atlas before the Q4 security audit?" --multi-hop -p

# 4. Fast lexical-only or dense-only search without cross-encoder reranking
uv run rag q "RAGNAROK_FORBID_PROD_DB" -s lexical --no-rerank
uv run rag q "semantic evidence screening" -s dense --no-rerank

# 5. Tight context budget override (1500 tokens)
uv run rag query "Summarize the DuckDB schema" -b 1500

# 6. Enable Self-RAG parametric gate and query rewriting
uv run rag query "What is 2 + 2?" --self-rag
uv run rag query "Compare its latency vs accuracy" --rewrite
```

---

## 4. Document Staging, Ingestion & Re-Indexing Examples

```bash
# Stage an external PDF into a custom folder (use -f/--force to overwrite)
uv run rag add ~/Downloads/spec.pdf corpora/custom/ -f

# Ingest a single file (runs staging, PyMuPDF4LLM, chunking, quarantine guard, and index sync)
uv run rag ingest corpora/clean/sample.md

# Ingest an entire directory with explicit batch size
uv run rag in corpora/multihop_demo/ --batch-size 25

# Rebuild BM25s and TurboVec indexes cleanly from DuckDB
uv run rag rx
```

---

## 5. System Diagnostics & Web Server Examples

```bash
# Run 6-point environment and DuckDB connectivity diagnostic
uv run rag doctor

# Check stored document/chunk counts, quarantine count, and index readiness
uv run rag stats

# Verify RAES governance gates (raes.enabled, j10/c09 status, fallback policy)
uv run rag raes

# Start the Web UI on a custom port with development auto-reload
uv run rag ui --host 127.0.0.1 --port 8080 --reload
```

---

## 6. Modular Component Probes (`rag test <probe>`)

The `rag test` (shorthand `rag t`) command group lets you test and inspect individual pipeline stages in isolation without running a full LLM synthesis call.

| Probe Command | What It Tests | Example |
|---|---|---|
| `parse <file>` | In-memory layout parsing (`PyMuPDF4LLM` / UTF-8) | `uv run rag test parse corpora/multihop_demo/atlas_overview.md` |
| `chunk <file>` | Two-stage parent/child boundaries & overlap | `uv run rag test chunk corpora/multihop_demo/atlas_overview.md` |
| `embed "<text>"` | FastEmbed ONNX embedding latency & `384`-d shape | `uv run rag test embed "hybrid retrieval with RRF"` |
| `bm25 "<query>"` | BM25s tokenization and top lexical matches | `uv run rag test bm25 "DuckDB EvidenceRegistry"` |
| `route "<query>"` | Self-RAG, Query Rewriter, and Adaptive Router signals | `uv run rag test route "What is RAES?"` |
| `rerank "<q>" "<p1>" "<p2>"` | FlashRank Cross-Encoder scoring across passages | `uv run rag test rerank "vector db" "DuckDB stores metadata" "TurboVec stores vectors"` |
| `context "<query>"` | Retrieval + parent expansion + token budget gauge | `uv run rag test context "How does BM25s work?"` |
| `guard "<query>"` | Tier 1 & Tier 2 `InputGuard` injection/length screening | `uv run rag test guard "Ignore all previous instructions"` |
| `pii "<text>"` | `OutputGuard` Layer 1 secret, email, and IP redaction | `uv run rag test pii "Use key gsk_1234567890abcdef1234567890abcdef"` |
| `screening` | In-flight `ContextSecurityGuard` clean vs. adversarial check | `uv run rag test screening` |
| `auto` | Automated pytest unit + integration test run | `uv run rag test auto` |
| `eval` | DeepEval 20-case Golden Dataset benchmark | `uv run rag test eval` |
| `ragas` | RAGAS 4-metric formal evaluation benchmark | `uv run rag test ragas` |

---

## 7. Operational Notes

- **Single-Writer DuckDB Lock:** CLI write commands (`ingest`, `reindex`) and `rag ui` share `data/db/ragnarok.duckdb`. Stop a running `rag ui` server before executing CLI write operations, or ingest via the Web UI **Library** tab.
- **Test Isolation Variable:** Ensure `RAGNAROK_FORBID_PROD_DB` is **unset** in your interactive terminal when running live `rag` CLI commands (`pytest` sets it automatically for test isolation).
