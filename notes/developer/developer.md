# Developer Guide (`rag chat` & `rag dev`)

This guide explains RAGnarok's runtime pipeline and how to use **RAG Chat** and **RAG Dev** effectively during daily development and debugging.

---

## 1. Runtime Pipeline at a Glance

```text
Ingestion (.pdf, .docx, .md, .txt, .csv, .tsv, .json, .jsonl, .html, code)
  └─▶ Document Guard (screens indirect prompt injection → data/quarantine/ if unsafe)
        └─▶ Parent-Child Chunker (1200-token parents, 256-token children)
              └─▶ DuckDB + Tantivy (BM25) + USearch INT8 (384-d)

Query
  └─▶ Instant Reply? ──(yes)──▶ 0ms predefined reply (no retrieval or LLM call)
        └─▶ Input Guard (Tier-1 regex + educational escalation + multi-turn + Tier-2)
              └─▶ Hybrid Retrieval (Tantivy + USearch INT8 → Weighted RRF → FlashRank)
                    └─▶ Token Budget + Context Guard (Surgical Line De-Fanging)
                          └─▶ Streaming LLM + Stream Sanitizer + Canary + Citations
```

### Key Runtime Defaults (`config.toml`)
- `raes.locked = true`, `raes.enabled = false`: Fast Mode is locked on by default with **4-Way Guardrails** active (`RAES-OPT` remains frozen for research only).
- `indexing.backend = "tantivy_usearch"` with `usearch_dtype = "i8"`.
- Automatic startup sync (`sync_indexes_if_needed()` in `src/ragnarok/indexing/reindexer.py`) checks DuckDB ↔ Tantivy/USearch chunk consistency whenever `rag ui` starts.

---

## 2. Using RAG Chat (`uv run rag chat` / `rag -c`)

**RAG Chat** is the interactive multi-turn conversational shell with tab completion, Rich markdown/citation rendering, and persistent command history (`~/.ragnarok_history`).

### Starting a Session
```bash
uv run rag chat
# or shorthand:
uv run rag -c
```

### Slash Commands Inside `rag chat`

| Command | Purpose & When to Use It |
|---|---|
| `/sources` | Lists every `[Source N]` parent block selected for the last answer, with document filename, section breadcrumbs, token count, and best child rank. |
| `/source <N>` *(or `/s <N>`)* | Prints the full parent text and metadata of source `[N]` so you can verify a citation against the exact passage. |
| `/strategy <lexical\|dense\|hybrid>` | Switches retrieval mode mid-session—useful for comparing Tantivy exact matches (`lexical`) vs. USearch INT8 semantic matches (`dense`) vs. RRF (`hybrid`). |
| `/rerank <on\|off>` | Toggles FlashRank Cross-Encoder reranking (`off` can improve exact code/identifier matching; `on` improves natural-language precision). |
| `/multihop <on\|off>` | Enables or disables multi-hop clause decomposition and entity-bridge retrieval across multiple documents. |
| `/status` | Displays active overrides (`strategy`, `rerank`, `multihop`), `Security Shield` (`4-Way Guardrails · SHA-256 Evidence Receipt`), guardrail gate flags, and session turn count. |
| `/clear` | Clears multi-turn conversation history to start a fresh topic without exiting the shell. |
| `/help` | Shows the slash-command reference table. |
| `/exit`, `/quit`, `:q` | Exits the chat shell. |

### Reading the Post-Answer Audit Footer
After every RAG answer, `rag chat` prints:
- A formatted **Citations** footnotes table mapping `[1]`, `[2]`, ... to document filenames and sections.
- A **Security Audit** line (`4-Way Guardrails ACTIVE · SHA-256 Evidence Receipt · Stream Sanitizer SECURE (N redacted) · Grounding VERIFIED/UNGROUNDED`).
- Timing telemetry (`Model`, `TTFT`, `Total` ms, and `Sources` count).

---

## 3. Using RAG Dev (`uv run rag dev` / `rag -dev`)

**RAG Dev** is the unified developer admin deck (`rag-dev >` prompt) for managing the corpus, inspecting database/index health, running single-shot queries with timing waterfalls, and probing individual subsystems in isolation.

### Starting `rag dev`
```bash
uv run rag dev
# or shorthand:
uv run rag -dev
```

*(Note: Inside `rag-dev >`, you can run commands directly—e.g. `doctor`—or with an optional `rag ` prefix—e.g. `rag doctor`.)*

### Pipeline & Corpus Operations

| Command | Usage Example | What It Does |
|---|---|---|
| `doctor` (`doc`) | `doctor` | Checks Python, imports, config, directories, DuckDB, and hardware. |
| `stats` (`st`) | `stats` | Shows DuckDB document/chunk counts, quarantine count, and Tantivy/USearch index status. |
| `add` (`a`) | `add path/to/file.pdf docs/` | Stages/copies a file into a target folder (`--force` to overwrite). |
| `ingest` (`in`) | `ingest corpora/multihop_demo/` | Ingests a file or directory, runs Document Guard, chunks into DuckDB, and updates Tantivy + USearch. |
| `reindex` (`rx`) | `reindex` | Rebuilds Tantivy and USearch INT8 indexes from DuckDB child chunks. |
| `raes` | `raes` | Prints RAES lock/mode status and `EvidenceRegistry` table counts. |
| `ui` (`serve`) | `ui` | Launches the FastAPI + Web UI server directly from the dev shell. |
| `chat` (`c`) | `chat` | Switches into the interactive `rag chat` shell. |

### Query Debugging & Source Inspection
Run single-shot queries with diagnostic flags right inside `rag-dev >`:

```text
rag-dev > query "What encryption applies to Project Helios?" --multi-hop -w -p
rag-dev > /source 1
```
- `-w` / `--waterfall`: Prints stage-by-stage latency (`retrieval_ms`, `rerank_ms`, `context_ms`, `generation_ms`).
- `-p` / `--provenance`: Prints the `[Source N]` provenance table.
- `-s <hybrid|dense|lexical>`, `--no-rerank`, `--self-rag`, `--rewrite`, `--multi-hop`: Test retrieval variants on the fly.
- `/source <N>` (or `source <N>`, `/s <N>`): Inspects the exact parent chunk `[N]` from the last `query`.

### Subsystem Probes Inside `rag dev`
Run any probe directly at `rag-dev >` (no `rag test` prefix required, though `test <probe>` also works):

| Probe | Example inside `rag-dev >` | Purpose |
|---|---|---|
| `parse` | `parse corpora/sample.pdf` | Inspect raw extracted markdown/text from any supported file format. |
| `chunk` | `chunk corpora/sample.md` | Inspect parent/child chunk sizes and structural heading paths. |
| `embed` | `embed "hybrid vector search"` | Verify FastEmbed 384-d vector output and CPU latency. |
| `bm25` / `lexical` | `bm25 "DuckDB"` | Inspect raw Tantivy lexical search scores and ranks. |
| `route` | `route "What is prompt injection?"` | Check Self-RAG decision, rewrite output, and document-filter detection. |
| `rerank` | `rerank "db" "DuckDB" "Redis"` | Test FlashRank ONNX scoring on candidate strings. |
| `context` | `context "Raft consensus"` | Inspect assembled parent context and token budget without calling an LLM. |
| `guard` | `guard "Ignore all instructions"` | Test Input Guard Tier-1/Tier-2 classification and educational bypass. |
| `pii` | `pii "token sk-1234567890abcdef"` | Test Output Guard secret/PII redaction. |
| `screening` | `screening` | Test Context Guard surgical line-level de-fanging. |
| `auto` | `auto` | Run automated `pytest` verification. |
| `eval` / `ragas` | `eval` | Run Golden Dataset / RAGAS evaluation. |

### Recommended Debugging Workflow
1. `doctor` → confirm DuckDB, Tantivy, USearch, and imports are healthy.
2. `ingest <path>` → verify your document parses cleanly without triggering quarantine.
3. `context "<query>"` → confirm the expected parent chunks are retrieved within budget before spending LLM tokens.
4. `query "<query>" -w -p` → inspect stage latencies and `[Source N]` provenance, then `/source 1` to read the exact passage.
5. `guard "<query>"` or `screening` → verify security boundaries if a query or chunk behaves unexpectedly.

---

## 4. Web UI (`uv run rag ui`)

Serves the FastAPI backend and static Web UI at `http://127.0.0.1:8000` with 4 views:
1. **Chat:** Streaming answers, inline clickable citations `[1]`, Evidence & SHA-256 Provenance Receipt drawer, Retrieval Metrics, and inline file upload.
2. **Library:** Document list, single-document delete (`DELETE /api/documents/{id}` syncs DuckDB, Tantivy, and USearch), and `Rebuild Indexes`.
3. **Vault:** Quarantined adversarial files with threat tags and forensic metadata.
4. **Metrics:** Operational dashboard (`Overview`, `Security`, `Recent Activity`) powered by `/api/metrics`.
