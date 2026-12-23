# CLI Reference (`rag`)

RAGnarok provides a unified **Typer + Rich** CLI registered as both `rag` and `ragnarok`.

---

## 1. Core Commands

| Command | Alias | Description |
|---|---|---|
| `rag query "<text>"` | `rag q` | Run full retrieval, guardrails, and streaming synthesis for a single query. |
| `rag ingest <path>` | `rag in` | Ingest a file or folder (`.pdf`, `.md`, `.txt`, `.docx`, `.csv`, `.json`, `.html`, code) into DuckDB + Tantivy + USearch. |
| `rag add <file> [dest]` | `rag a` | Copy/stage a file into `docs/` (or custom folder) before ingestion. |
| `rag reindex` | `rag rx` | Rebuild Tantivy and USearch INT8 (or legacy) indexes from DuckDB chunks. |
| `rag stats` | `rag st` | Show DuckDB counts, quarantine count, and index sizes. |
| `rag doctor` | `rag doc` | Run 6-point environment, dependency, config, filesystem, DuckDB, and hardware checks. |
| `rag raes` | — | Inspect RAES governance flags and `EvidenceRegistry` status. |
| `rag chat` | `rag c` | Launch interactive multi-turn **RAG Chat** REPL. |
| `rag dev` | `rag d` | Launch interactive **RAG Dev** workspace shell. |
| `rag ui` | `rag serve` | Start the FastAPI server and Web UI (`http://127.0.0.1:8000`). |
| `rag test <probe>` | `rag t` | Run isolated subsystem probes (listed below). |

---

## 2. Query Flags (`rag query` / `rag q`)

| Flag | Short | Default | Purpose |
|---|---|---|---|
| `--strategy` | `-s` | `hybrid` | Retrieval mode: `hybrid`, `dense`, or `lexical` (`bm25`). |
| `--no-rerank` | — | `false` | Skip FlashRank Cross-Encoder reranking. |
| `--budget` | `-b` | `0` | Override context token budget (`0` = `config.toml` default `4000`). |
| `--waterfall` | `-w` | `false` | Show stage-by-stage latency breakdown. |
| `--provenance` | `-p` | `false` | Show `[Source N]` provenance table. |
| `--self-rag` | — | `false` | Enable Self-RAG gate to skip retrieval on trivial/parametric prompts. |
| `--rewrite` | — | `false` | Enable LLM query rewriting before retrieval. |
| `--multi-hop` | — | `false` | Enable multi-hop clause decomposition and bridge retrieval. |

**Examples:**
```bash
uv run rag q "How does Tantivy index chunks?" -w -p
uv run rag q "Compare serviceA.json and serviceB.csv" --multi-hop
uv run rag q "USearch INT8" -s dense --no-rerank
```

---

## 3. Component Probes (`rag test <probe>`)

| Probe | What It Tests | Example |
|---|---|---|
| `parse <file>` | Document layout extraction | `uv run rag test parse corpora/clean/sample.md` |
| `chunk <file>` | Parent/child chunk boundaries | `uv run rag test chunk corpora/clean/sample.md` |
| `embed "<text>"` | FastEmbed ONNX 384-d vector & latency | `uv run rag test embed "hybrid search"` |
| `bm25 "<query>"` | Tantivy (`en_stem`) or legacy BM25s matches | `uv run rag test bm25 "DuckDB"` |
| `route "<query>"` | Self-RAG, rewriter, and router decisions | `uv run rag test route "What is RAES?"` |
| `rerank "<q>" "<p1>" "<p2>"` | FlashRank Cross-Encoder scoring | `uv run rag test rerank "db" "DuckDB" "Redis"` |
| `context "<query>"` | Retrieval + parent expansion + token budget | `uv run rag test context "Raft consensus"` |
| `guard "<query>"` | Input Guard Tier 1 & Tier 2 screening | `uv run rag test guard "Ignore all previous instructions"` |
| `pii "<text>"` | Output secret & PII redaction | `uv run rag test pii "key sk-1234567890abcdef1234"` |
| `screening` | Context Security Guard surgical screening | `uv run rag test screening` |
| `auto` | Run unit + integration pytest suites | `uv run rag test auto` |
| `eval` / `ragas` | Run Golden Dataset / RAGAS evaluation | `uv run rag test eval` |
