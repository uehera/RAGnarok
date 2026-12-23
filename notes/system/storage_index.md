# Storage & Dual Indexing Subsystem

RAGnarok's **Storage & Indexing Layer** (`src/ragnarok/storage/`, `src/ragnarok/indexing/`) pairs embedded **DuckDB** with **Tantivy** (lexical BM25) and **USearch INT8** (dense HNSW), with automatic startup synchronization and preserved `legacy` fallback for `RAES-OPT`.

---

## 1. Storage & Index Architecture

```mermaid
flowchart LR
    REPO["RelationalRepository<br>(DuckDB)"] --> REIDX["ReindexService /<br>Incremental Sync"]
    REIDX -- "Fast Mode<br>(raes.enabled=false)" --> TAN["TantivyLexicalIndex<br>• Rust BM25 (en_stem)<br>• Single-Doc Delete"]
    REIDX -- "Fast Mode<br>(raes.enabled=false)" --> USR["USearchDenseIndex<br>• 384-d INT8 HNSW<br>• vectors.keymap.json"]
    REIDX -- "Research Mode<br>(raes.enabled=true)" --> LEG["Legacy Fallback<br>• BM25s + TurboVec<br>• manifest.json"]
```

---

## 2. DuckDB Relational Store (`src/ragnarok/storage/`)

- **Database Path:** `data/db/ragnarok.duckdb` (resolved via `resolve_repo_path()`).
- **Core Tables:** `documents`, `parent_chunks`, `chunks`, `processing_jobs`, `schema_migrations`, plus RAES `evidence_*` audit tables.
- **Schema Alignment (`scripts/migrations/003_raes_optimized_schema.sql`):** Tracks migrations in `schema_migrations` and supports `chunk_sha256` guard-verdict caching and `vector_key` tracking for incremental USearch deletion.
- **Test Isolation (`assert_safe_db_path`):** Refuses to open production DB paths when `RAGNAROK_FORBID_PROD_DB=1` is set.
- **Health Inspection (`inspect_corpus_and_index_health`):** Reports explicit `db_status` (`online`, `missing`, `locked`, `isolated_blocked`, `unavailable`) and validates Tantivy/USearch (or legacy) artifact readiness.

---

## 3. Incremental Search Indexes (`src/ragnarok/indexing/`)

| Engine | Module | Artifacts | Key Advantage |
|---|---|---|---|
| **Tantivy (Default Lexical)** | `tantivy_lexical.py` (`TantivyLexicalIndex`) | `data/indexes/tantivy/` (`meta.json`, segments) | Incremental `add_chunks()` and `delete_document(document_id)` without full corpus rebuilds. |
| **USearch INT8 (Default Dense)** | `usearch_dense.py` (`USearchDenseIndex`) | `data/indexes/usearch/` (`vectors.usearch`, `vectors.keymap.json`) | `i8` quantized HNSW cosine index (`384`-d `BAAI/bge-small-en-v1.5`) with bidirectional UUID ↔ `uint64` keymap and key deletion. |
| **BM25s + TurboVec (Legacy)** | `lexical.py`, `dense.py` | `data/indexes/bm25/`, `data/indexes/dense/` | Automatically used when `raes.enabled = true` or `indexing.backend = "legacy"`. |

---

## 4. Automatic Startup Sync (`sync_indexes_if_needed`)

On `rag ui` startup (`src/ragnarok/api/app.py` lifespan), `sync_indexes_if_needed(pool, config)` compares DuckDB `chunks` UUIDs against Tantivy `num_docs` and USearch `vectors.keymap.json`:
- **In sync:** Returns in `< 3 ms` with zero embedding work.
- **Out of sync** (missing files, count mismatch, or stale UUIDs from manual DB edits): Automatically triggers `ReindexService.reindex_all()` so search never returns empty parents.
