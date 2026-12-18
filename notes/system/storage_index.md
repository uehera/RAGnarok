# Storage & Dual Indexing Architecture

RAGnarok replaces external database clusters and vector daemons with an **embedded, in-process Storage Triad**:

1. **DuckDB Relational Vault & RAES Evidence Registry** (`src/ragnarok/storage/`, `src/ragnarok/evidence/`) — ACID metadata, full parent-chunk text, job tracking, and cryptographic passage provenance.
2. **BM25s Lexical Index** (`src/ragnarok/indexing/lexical.py`) — Sparse inverted index for exact keywords, identifiers, acronyms, and error codes.
3. **TurboVec Dense Vector Index** (`src/ragnarok/indexing/dense.py`) — `384`-dimensional ONNX semantic similarity search (`FastEmbed`) with metadata allowlist filtering.

---

## 1. Storage Triad Topology

```mermaid
flowchart TD
    PIPE["Clean Parent & Child Chunks<br>(from IngestionPipeline)"] --> REPO["RelationalRepository<br>• Batch executemany Transaction<br>• 4096-Entry Parent LRU Cache"]
    PIPE --> REG["EvidenceRegistry<br>• SHA-256 Passage Hashes<br>• Content Versioning & Audit Logs"]

    REPO --> DDB[("Embedded DuckDB<br>data/db/ragnarok.duckdb")]
    REG --> DDB

    DDB -- "ChildChunk Texts" --> REIDX["ReindexService<br>• reindex_all()<br>• reindex_document() (Incremental)<br>• sync_after_delete()"]

    REIDX --> BM25["LexicalIndex (BM25s)<br>• Lowercase + en_plus Stopwords<br>• Snowball Stemming<br>• Staged Atomic Swap"]
    REIDX --> DENSE["DenseIndex (TurboVec)<br>• FastEmbed (BAAI/bge-small-en-v1.5)<br>• L2 Cosine Normalization<br>• VectorIdMap (UUID <-> uint64)"]

    BM25 --> BMDIR[("data/indexes/bm25/<br>manifest.json + chunk_ids.json + *.npy")]
    DENSE --> DNDIR[("data/indexes/dense/<br>manifest.json + id_map.json + index.tvim")]
```

---

## 2. Embedded DuckDB Vault (`storage/` & `evidence/`)

### 2.1 Connection Management & Isolation (`DatabasePool`)
- **Single-File Embedded Engine:** Connects directly to `data/db/ragnarok.duckdb` using `duckdb.connect()`, eliminating network serialization and external service setup.
- **Thread Safety:** `DatabasePool` (`src/ragnarok/storage/database.py`) synchronizes connection and cursor operations through a re-entrant lock (`threading.RLock`), providing DBAPI-compatible `DuckDBConnectionWrapper` and `DuckDBCursorWrapper` context managers with explicit `BEGIN TRANSACTION` / `COMMIT` / `ROLLBACK` semantics.
- **CWD-Independent Resolution:** `get_db_pool()` resolves relative database paths against the repository root (`_REPO_ROOT`) and maintains a shared pool registry closed cleanly on FastAPI `lifespan` shutdown (`close_all_pools()`).
- **Production DB Protection (`assert_safe_db_path`):** Whenever `RAGNAROK_FORBID_PROD_DB=1` or `PYTEST_CURRENT_TEST` is set, any attempt to open `data/db/ragnarok.duckdb` or `data/experiments/*` raises `PermissionError` immediately.
- **Unified Corpus & Index Health (`inspect_corpus_and_index_health`):** Shared by `/api/stats`, `/api/metrics`, and `rag stats`, reporting explicit `db_status` (`online`, `missing`, `locked`, `invalid_schema`, `isolated_blocked`, `unavailable`) without creating missing DB files or converting unavailable counts to `0`, and validating BM25s (`manifest.json`, `chunk_ids.json`, `params.index.json`) and TurboVec (`manifest.json`, `index.tvim`, `id_map.json`) artifacts.

### 2.2 Relational & RAES Audit Schema

| Table | Primary Key | Role & Key Columns |
|---|---|---|
| `documents` | `document_id` (UUID) | File metadata (`filename`, `raw_file_path`, `parsed_file_path`, `file_type`, `file_size_bytes`), unique SHA-256 `checksum`, `status` (`stored`, `parsing`, `parsed`, `failed`), `created_at`. |
| `parent_chunks` | `parent_chunk_id` (UUID) | Coarse `2000`-token synthesis sections (`document_id`, `content`, `parent_index`, `heading_path TEXT[]`, `UNIQUE(document_id, parent_index)`). |
| `chunks` | `chunk_id` (UUID) | Fine `500`-token search chunks (`document_id`, `parent_chunk_id`, `content`, `chunk_index`, `heading_path TEXT[]`, `UNIQUE(document_id, chunk_index)`). |
| `processing_jobs` | `job_id` (UUID) | Pipeline stage tracker (`document_id`, `stage`, `error_message`, `started_at`, `completed_at`). |
| `evidence_records` | `evidence_id` (UUID) | Canonical passage hashes (`normalized_passage_hash`) and `content_version` for post-retrieval tamper detection. |
| `evidence_instances` | Instance ID | Per-query retrieved evidence instances bound to `evidence_records`. |
| `evidence_assessments` | Assessment ID | Append-only per-item RAES risk outputs (`PRA`, `IRA`, `InRA`, `CRA`). |
| `eligibility_decisions` | Decision ID | Policy admission and `EvidenceOptimizer` selection audit logs. |

Secondary indexes (`idx_documents_checksum`, `idx_parent_chunks_document_id`, `idx_chunks_document_id`, `idx_chunks_parent_chunk_id`, `idx_processing_jobs_document_id`, `idx_processing_jobs_stage`) keep primary-key and foreign-key lookups fast.

### 2.3 Warm-Path Caching & Batching Optimizations
- **Batch Chunk Persistence (`persist_chunks_atomically`):** Uses parameterized `cur.executemany(...)` to insert all `parent_chunks` and `chunks` for a document in one transaction instead of row-by-row round-trips.
- **Read-Through Parent LRU Cache (`4096` entries):** `RelationalRepository.get_parent_chunks_by_ids()` and `EvidenceRegistry` cache warm parent passages and evidence metadata in memory (`OrderedDict` protected by `threading.Lock`), automatically invalidating keys on `delete_document()` or `delete_parent_chunk()`.
- **Batched Audit & Hash Verification:** `EvidenceRegistry.record_query_audit_batch()` writes query instances, assessments, and eligibility decisions in a single transaction, and `verify_records_batch()` verifies live chunk hashes against DuckDB in one batched query before LLM generation.

---

## 3. Lexical Indexing (`LexicalIndex` / `bm25s`)

`LexicalIndex` (`src/ragnarok/indexing/lexical.py`) provides exact keyword, acronym, and identifier matching using `bm25s[core]` (`method="lucene"`).

### 3.1 Tokenization & Bijective UUID Mapping
- **Consistent Query/Corpus Tokenization:** Both `tokenize_corpus()` and `tokenize_query()` apply identical configuration from `[lexical_retrieval]`:
  - `case = "lowercase"`
  - `stop_words_removed = true` (`"en_plus"` stopword list)
  - `stemming_enabled = true` (English Snowball stemmer via `PyStemmer` when available)
- **Ordered UUID Mapping (`chunk_ids.json`):** `bm25s` indexes documents by integer row position (`0..N-1`). `LexicalIndex` maintains a 1:1 `chunk_ids: list[UUID]` array so integer search hits translate deterministically back to DuckDB `chunk_id` UUIDs.

---

## 4. Dense Vector Indexing (`DenseIndex` / `TurboVec`)

`DenseIndex` (`src/ragnarok/indexing/dense.py`) provides semantic similarity search without loading PyTorch at query time.

### 4.1 Embeddings & `VectorIdMap`
- **FastEmbed ONNX Embedder (`FastEmbedEmbedder`):** Uses `BAAI/bge-small-en-v1.5` (`384` dimensions, `batch_size=100`, locally cached in `models/fastembed_cache` when present) inside a thread-safe singleton `_EMBEDDER_CACHE`.
- **Dimension & Cosine Enforcement (`_embed_and_normalize`):** Every batch validates `shape[1] == vector_dimension` (`384`) and applies `l2_normalize()` when `similarity_metric == "cosine"`.
- **Bidirectional Handle Translation (`VectorIdMap`):** TurboVec `IdMapIndex` (`bit_width=4`) indexes vectors under `uint64` integer handles. `VectorIdMap` (`id_map.json`) maintains a lossless bijection (`uuid_to_id` and `id_to_uuid`) between DuckDB `UUID` keys and TurboVec `uint64` handles.
- **Metadata Allowlist Filtering:** When `allowlist: list[UUID]` is passed to `DenseIndex.search()`, UUIDs are translated to `uint64` handles before TurboVec search. If an explicit allowlist is empty or yields zero registered handles, search short-circuits immediately and returns `[]`.

---

## 5. `ReindexService` & Atomic Staged Persistence

`ReindexService` (`src/ragnarok/indexing/reindexer.py`) coordinates index synchronization directly from DuckDB `chunks` without re-parsing source files:

| Operation | Method | Behavior |
|---|---|---|
| **Full Rebuild** | `reindex_all()` | Reads all child chunks from DuckDB, rebuilds both `LexicalIndex` and `DenseIndex`, and persists both atomically. |
| **Incremental Add** | `reindex_document(document_id)` | Loads existing `DenseIndex`, embeds and appends **only** the new document's chunks via `add_chunks()`, and rebuilds `LexicalIndex` from a single cached chunk list. |
| **Deletion Sync** | `sync_after_delete()` | Rebuilds both indexes from DuckDB so deleted documents are immediately purged from search results. |

### 5.1 Index Filesystem & Integrity Guarantees

```text
data/indexes/
├── bm25/
│   ├── manifest.json          # format_version=1, backend="bm25s", chunk_count, tokenizer flags, updated_at
│   ├── chunk_ids.json         # Ordered UUID array (length == chunk_count)
│   ├── data.csc.index.npy     # Sparse CSC values
│   ├── indices.csc.index.npy  # Sparse CSC row indices
│   ├── indptr.csc.index.npy   # Sparse CSC column pointers
│   ├── params.index.json      # BM25s hyperparameters
│   └── vocab.index.json       # Term vocabulary
└── dense/
    ├── manifest.json          # format_version=1, backend="turbovec", vector_count, vector_dimension=384, model
    ├── id_map.json            # Bidirectional UUID <-> uint64 mapping (length == vector_count)
    └── index.tvim             # TurboVec IdMapIndex binary file
```

1. **Atomic Staged Swap:** Both `LexicalIndex.save()` and `DenseIndex.save()` write all index files, ID maps, and `manifest.json` into a sibling temporary staging directory first, then swap them into `data/indexes/{bm25,dense}/` (preserving `.gitkeep`). An interrupted write never leaves `chunk_ids.json` or `id_map.json` out of sync with matrix/vector files.
2. **Load-Time Parity Checks:**
   - `LexicalIndex.load()` validates `chunk_ids.json` JSON integrity and confirms `manifest.json` `chunk_count == len(chunk_ids)`.
   - `DenseIndex.load()` confirms `len(index) == len(id_map)`.
   - Any mismatch logs a warning and returns an empty index safely rather than returning corrupted UUID mappings.
3. **Empty-Index Cleanup:** When `reindex_all()` runs against an empty database (`0` chunks), `LexicalIndex.save()` deletes stale `chunk_ids.json` and `*.npy` artifacts while writing `manifest.json` (`chunk_count: 0`), preventing deleted passages from remaining searchable.
4. **Retrieval Mtime Caching:** During queries, the retrieval pipeline caches loaded `LexicalIndex` and `DenseIndex` instances in memory keyed by directory file modification timestamps (`_dir_signature`), automatically reloading whenever an index is updated on disk.
