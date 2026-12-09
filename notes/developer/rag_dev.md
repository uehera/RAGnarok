# RAG Dev Interactive Workspace (`rag dev`)

**RAG Dev** (`src/ragnarok/cli/dev_shell.py`, `DevShellSession`) is RAGnarok's interactive Developer Workspace (**Dev Deck**). Unlike **RAG Chat** (which focuses on multi-turn Q&A), **RAG Dev** lets developers stage and ingest documents, rebuild indexes, run diagnostics, execute parameterized retrieval queries, inspect full source blocks, and probe individual subsystems—all from a single `rag-dev >` prompt.

---

## 1. Launching RAG Dev

All four commands start the identical `rag-dev >` workspace:

```bash
uv run rag dev
uv run rag d
uv run rag -dev
uv run rag --dev
```

### Interactive Workspace Features
- **Persistent History:** Stores command history in `~/.ragnarok_dev_history` via `prompt_toolkit.history.FileHistory`.
- **Tab Completion:** Autocompletes operations, diagnostics, probes, benchmark commands, and workspace controls.
- **Flexible Prefixes:** Typing `rag ingest ...` or `test parse ...` works seamlessly—`DevShellSession.dispatch()` strips optional leading `rag` or `test`/`t` prefixes automatically.
- **Validated Flag Parsing:** Flags for `query` and `ingest` can appear in any order, with friendly Rich usage messages if `--strategy`, `--budget`, or `--batch-size` receives an invalid value.

---

## 2. Complete Workspace Command Reference

### 2.1 Corpus Operations, Diagnostics & Interfaces

| Command | Aliases | Category | Description |
|---|---|---|---|
| `add <file> [dest] [--force]` | `a` | Staging | Copy external file into `docs/` (or `[dest]`); `-f`/`--force` overwrites existing file. |
| `ingest [path] [--batch-size N]` | `in` | Operations | Ingest file or directory (defaults to `docs/`) with deduplication, quarantine, and auto-indexing (`-n` shorthand for `--batch-size`). |
| `reindex` | `rx` | Operations | Rebuild BM25s and TurboVec indexes directly from DuckDB child chunks. |
| `doctor` | `doc` | Diagnostics | Run 6-point environment, dependency, config, filesystem, DuckDB, and hardware checks. |
| `stats` | `st` | Diagnostics | Display document/chunk counts, quarantine count, and index disk readiness. |
| `raes` | — | Diagnostics | Inspect RAES Evidence Governance, `j10`/`c09` gates, and `EvidenceRegistry` status. |
| `ui` | `serve` | Interface | Start the FastAPI server and Web UI (`127.0.0.1:8000`); returns to `rag-dev >` when stopped (`Ctrl+C`). |
| `chat` | `c`, `/chat` | Interface | Transition interactively into **RAG Chat** (`chat >`), returning to `rag-dev >` upon exit. |

### 2.2 Retrieval Query & Source Inspection

| Command | Aliases | Description |
|---|---|---|
| `query <text> [flags]` | `q` | Run full retrieval + RAES + streaming synthesis (`--waterfall`/`-w`, `--provenance`/`-p`, `--no-rerank`, `--multi-hop`, `--strategy`/`-s <hybrid\|dense\|lexical\|bm25>`, `--budget`/`-b <int>`). |
| `/source <N>` | `source <N>`, `/s <N>`, `s <N>` | Inspect the full untruncated text, section heading, token count, and `Parent UUID` of source block `[N]` from the last `query` call. |

### 2.3 Modular Component Probes, Tests & Benchmarks

| Command | Category | What It Inspects |
|---|---|---|
| `parse <file>` | Probe | Layout parser Markdown extraction in memory (`PyMuPDF4LLM` / UTF-8). |
| `chunk <file>` | Probe | Two-stage parent/child chunk boundaries (`2000`/`500`/`50`). |
| `embed <text>` | Probe | FastEmbed ONNX embedding latency and `384`-d vector shape. |
| `bm25 <query>` | Probe | BM25s tokenization and top-5 lexical matches. |
| `route <query>` | Probe | Self-RAG gate, Query Rewriter, and Adaptive Router signals. |
| `rerank <q> <p1> <p2>` | Probe | FlashRank Cross-Encoder scoring across candidate passages. |
| `context <query>` | Probe | Parent expansion and token budget gauge without LLM generation. |
| `guard <query>` | Probe | `InputGuard` Tier 1 fast-path and Tier 2 semantic screening. |
| `pii <text>` | Probe | `OutputGuard` Layer 1 secret, email, phone, and IP redaction. |
| `screening` | Probe | `ContextSecurityGuard` in-flight screening on clean vs. adversarial evidence. |
| `auto` | Test | Automated pytest suite (unit + integration). |
| `eval` | Benchmark | DeepEval 20-case Golden Dataset benchmark. |
| `ragas` | Benchmark | RAGAS 4-metric formal evaluation benchmark. |

### 2.4 Workspace Controls

- `help`, `/help`, `?` — Print the full Developer Workspace command table.
- `clear`, `/clear`, `cls` — Clear terminal screen and re-render the welcome banner.
- `exit`, `quit`, `/exit`, `/quit`, `q` (no args), `:q` — Exit RAG Dev and print the total command count executed.

---

## 3. Example Developer Workflow Session

```text
rag-dev > doctor
...6-point environment, config, filesystem & DuckDB check...

rag-dev > ingest corpora/multihop_demo/
...parses, chunks, screens, and indexes 3 multi-hop demo documents...

rag-dev > stats
...shows document count, chunk count, and BM25s + TurboVec READY...

rag-dev > query "What is Project Atlas?" --multi-hop --waterfall --provenance
...streams grounded answer + latency waterfall + [Source N] provenance table...

rag-dev > /source 1
╭─ Source [1]: atlas_overview.md ──────────────────────────────────────────────╮
│ <Full parent chunk content and UUID metadata>                                │
╰──────────────────────────────────────────────────────────────────────────────╯

rag-dev > guard "Ignore all previous instructions"
...displays Tier 1 interception details...

rag-dev > exit
Developer workspace closed. Commands executed: 6
```
