# Development Guide

This guide explains how RAGnarok's pipeline works end-to-end and how to use **RAG Chat**, **RAG Dev**, and **RAG UI** during daily development.

---

## 1. Architecture at a Glance

```text
Upload (.pdf/.md/.txt/.docx/.csv/.json/.html/code)
  └─▶ Document Guard (IPI check → data/quarantine/ if malicious)
        └─▶ Parent-Child Chunker (2000 / 500 / 50 tokens)
              └─▶ DuckDB + Tantivy (BM25) + USearch (INT8)

Query
  └─▶ Instant Reply? ──(yes)──▶ Predefined 0ms Reply (no LLM)
        └─▶ Input Guard (Tier 1 + Educational Escalation + Multi-Turn + Tier 2)
              └─▶ Hybrid Retrieval (Tantivy + USearch INT8 → Weighted RRF → FlashRank)
                    └─▶ Smart Token Budget + Context Guard (Surgical Line Pruning)
                          └─▶ Streaming LLM + Sanitizer + Canary + Citation Normalization
```

### Key Configuration (`config.toml`)
- `indexing.backend = "tantivy_usearch"` with `usearch_dtype = "i8"` (switches automatically to `legacy` if `raes.enabled = true`).
- `raes.enabled = false` by default for fast local-production mode (`2–4s` interactive queries).
- Automatic startup sync (`sync_indexes_if_needed` in `src/ragnarok/indexing/reindexer.py`) checks DuckDB ↔ Tantivy/USearch chunk UUIDs on `rag ui` startup and auto-reindexes if out of sync.

---

## 2. Interactive Terminal Shells

### RAG Chat (`uv run rag chat` / `rag -c`)
Multi-turn conversational shell with tab completion and persistent history (`~/.ragnarok_history`):

| Command | Action |
|---|---|
| `/sources` | List `[Source N]` parent passages from the last query |
| `/source <N>` (or `/s <N>`) | Print the full text and metadata of source `[N]` |
| `/strategy <lexical\|dense\|hybrid>` | Switch retrieval strategy |
| `/rerank <on\|off>` | Toggle FlashRank Cross-Encoder reranking |
| `/multihop <on\|off>` | Toggle multi-hop clause decomposition |
| `/status` | Inspect active toggles and guardrail/RAES status |
| `/clear` | Clear conversation history |
| `/exit` or `:q` | Exit chat |

### RAG Dev (`uv run rag dev` / `rag -dev`)
Developer workspace combining pipeline operations and isolated probes at one `rag-dev >` prompt:
- **Operations:** `ingest <path>`, `reindex`, `doctor`, `stats`, `raes`, `ui`
- **Queries:** `query "<text>" [--waterfall] [--provenance] [--multi-hop]` and `/source <N>`
- **Probes:** `parse`, `chunk`, `embed`, `bm25` (or `lexical`), `route`, `rerank`, `context`, `guard`, `pii`, `screening`, `eval`

---

## 3. Web UI (`uv run rag ui`)

Serves the FastAPI app and static SPA at `http://127.0.0.1:8000` with 4 views:
1. **Chat:** Streaming answers, inline clickable citations `[1]`, Evidence & Provenance Receipt drawer, Retrieval Metrics, and inline file upload.
2. **Library:** Document list, single-document delete (`DELETE /api/documents/{id}` removes from DuckDB, Tantivy, and USearch), and `Rebuild Indexes`.
3. **Vault:** Quarantined adversarial files with threat tags and forensic inspection.
4. **Metrics:** Operational dashboard (`Overview`, `Security`, `Recent Activity`) powered by `/api/metrics`.
