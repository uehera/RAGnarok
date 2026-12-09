# Ingestion, Quarantine & Hierarchical Chunking

RAGnarok's **Ingestion Pipeline** (`src/ragnarok/ingestion/` + `src/ragnarok/guardrails/document_guard.py`) forms the **Write Path** that converts raw external files (`.pdf`, `.md`, `.txt`) into clean, deduplicated, security-screened parent-child passages.

By isolating parsing, threat scanning, and chunking from the interactive **Read Path**, heavy ingestion workloads never degrade live query latency, and untrusted payloads are stopped **before** any text reaches DuckDB or search indexes.

---

## 1. End-to-End Ingestion Pipeline

```mermaid
flowchart TD
    SRC["Inbound File (.pdf, .md, .txt)"] --> STAGE["1. StagingService<br>• Validate Format & Non-Empty File<br>• Streaming SHA-256 Hash (64 KiB Chunks)<br>• Archive to data/raw/"]
    STAGE --> DUP{"Duplicate Checksum<br>in DuckDB?"}

    DUP -- "Completed Document" --> SKIP["Idempotent Skip<br>Return (existing_doc, is_duplicate=True)"]
    DUP -- "Previously Failed / Quarantined" --> SKIPF["Skip Re-Processing<br>Return (failed_doc, is_duplicate=True)"]
    DUP -- "New or Incomplete" --> PARSE["2. DocumentParser<br>• PDF -> PyMuPDF4LLM Markdown<br>• MD / TXT -> Normalized UTF-8<br>• Persist to data/parsed/"]

    PARSE --> CHUNK["3. TwoStageChunker<br>• Stage A: Markdown Header Split (#, ##, ###)<br>• Stage B: Parent (2000 tok) -> Child (500 tok, 50 overlap)"]
    CHUNK --> GUARD{"4. DocumentSecurityGuard<br>(De-Obfuscation + IPI Signatures)"}

    GUARD -- "Threat Detected" --> QUAR["Quarantine Isolation<br>• Move/Copy to data/quarantine/<br>• Write Forensic JSON Sidecar<br>• Remove Raw Copy & Mark status = failed<br>• 0 Chunks / 0 Vectors Written"]
    GUARD -- "Clean" --> TX["5. Atomic DuckDB Persistence<br>• ParentChunks + ChildChunks (executemany)<br>• EvidenceRegistry Passage Hashes<br>• Job Stage -> completed"]
```

---

## 2. Stage 1: Validation, Deduplication & Staging (`StagingService`)

External files enter through `StagingService` (`src/ragnarok/ingestion/staging.py`), which enforces three guarantees before parsing begins:

1. **Format & File Validation (`validate_staging_file`):** Verifies the target exists, is a regular file, is non-empty, and matches configured `supported_formats` (`[".pdf", ".md", ".txt"]` in `config.toml`).
2. **Streaming Cryptographic Hashing (`compute_sha256`):** Reads the file in `65,536`-byte chunks to compute a deterministic SHA-256 fingerprint without loading large files completely into memory.
3. **Idempotent Deduplication & Resume:**
   - Queries DuckDB (`documents.checksum`). If an identical checksum already has persisted chunks, ingestion returns `(existing_doc, is_duplicate=True)` with zero redundant chunking or embedding.
   - If an identical file previously failed security screening (`status = 'failed'`), RAGnarok refuses to resume or re-quarantine it.
   - If a previous run stalled after staging but before chunking, `IngestionPipeline.process_file()` resumes from the existing `document_id` and its latest `processing_jobs` entry.

### Processing Job Lifecycle (`processing_jobs`)

```text
  queued ──► parsing ──► chunking ──► indexing ──► completed
     │          │           │            │
     └──────────┴───────────┴────────────┴──► failed (with error_message)
```

---

## 3. Stage 2: Layout-Aware Parsing (`DocumentParser`)

Plain text extraction often destroys document structure—flattening headings, breaking multi-column tables, and merging code blocks into prose. `DocumentParser` (`src/ragnarok/ingestion/parser.py`) preserves structure so downstream chunking respects semantic boundaries:

| File Format | Extraction Engine | Output Artifacts |
|---|---|---|
| `.pdf` | **PyMuPDF4LLM** | Structured Markdown with headings (`#`, `##`, `###`), lists, and tables written to `data/parsed/`. |
| `.md`, `.txt` | Direct UTF-8 file read | Normalized UTF-8 Markdown/text written to `data/parsed/`. |

- Every parse reads directly from the document's canonical `raw_file_path` (avoiding stale filename-stem cache collisions when different files share a basename).
- On parse completion, the document status updates to `parsed` in DuckDB.

---

## 4. Stage 3: Two-Stage Hierarchical Chunking (`TwoStageChunker`)

### 4.1 Solving the Chunk Granularity Dilemma
Single-size chunking forces a compromise between **search precision** and **answer completeness**:
- **Small chunks (`~500` tokens):** Concentrate embeddings on specific concepts, symbols, or error codes, improving lexical and dense recall. Alone, however, they often miss surrounding caveats or definitions.
- **Large chunks (`~2000` tokens):** Provide rich multi-paragraph context for LLM reasoning, but dilute dense vector representations across multiple topics.

RAGnarok resolves this in `src/ragnarok/ingestion/chunker.py` by linking **fine-grained search units (`ChildChunk`)** to **coarse-grained synthesis windows (`ParentChunk`)**:

| Parameter (`config.toml` `[chunking]`) | Default Value | Purpose |
|---|---|---|
| `strategy` | `markdown_header_recursive` | Splits by Markdown headings first, then recursively by `separators`. |
| `heading_levels` | `["#", "##", "###"]` | Structural boundaries used to group coherent sections and populate `heading_path`. |
| `parent_target_size` | `2000` tokens | Maximum token budget per `ParentChunk` stored in DuckDB (never vectorized). |
| `parent_overlap` | `0` tokens | Clean non-overlapping parent boundaries. |
| `child_target_size` | `500` tokens | Target token size per `ChildChunk` indexed in BM25s and TurboVec. |
| `child_overlap` | `50` tokens | Sliding overlap between consecutive child chunks so facts spanning boundaries stay intact. |
| `separators` | `["\n\n", "\n", " ", ""]` | Fallback split hierarchy for sections without headers. |
| `size_counter` / `fallback_counter` | `transformers.AutoTokenizer` / `tiktoken` | Accurate BPE token counting with deterministic offline character-ratio fallback `(len(text) + 3) // 4`. |

### 4.2 Parent-Child Lineage & Edge Cases

```text
  Parsed Markdown Document
    │
    ├── ParentChunk 0  (<= 2000 tok, heading_path=["Architecture", "Storage"])
    │     ├── ChildChunk 0  (500 tok, parent_chunk_id = P0)  ──► Indexed in BM25s + TurboVec
    │     ├── ChildChunk 1  (500 tok, 50 overlap, parent_chunk_id = P0)
    │     └── ChildChunk 2  (remaining tok, parent_chunk_id = P0)
    │
    └── ParentChunk 1  (<= 2000 tok, heading_path=["Architecture", "Security"])
          └── ChildChunk 3  (<= 500 tok, parent_chunk_id = P1)
```

- **Oversized Headerless Sections:** If a single section (e.g., a large table or code block) exceeds `parent_target_size` (`2000` tokens), `TwoStageChunker` recursively splits it along `separators` (`\n\n`, `\n`, spaces) so no parent exceeds the token bound.
- **Provenance Preservation:** Every `ParentChunk` and `ChildChunk` carries its active `heading_path` array and deterministic `document_id` / `parent_chunk_id` foreign keys.

---

## 5. Stage 4: Pre-Storage Quarantine Perimeter (`DocumentSecurityGuard`)

External documents are treated as **untrusted inputs**. An attacker can embed hidden directives inside a PDF or Markdown file—known as **Indirect Prompt Injection (IPI)**—so that retrieving that passage later hijacks the LLM's behavior.

RAGnarok enforces a **pre-persistence security barrier** (`DocumentSecurityGuard` in `src/ragnarok/guardrails/document_guard.py`) before any chunk is written to DuckDB or indexed:

1. **Shared Normalization (`guardrails/normalization.py`):** Decodes obfuscated variants (zero-width characters, homoglyphs, encoded payloads) prior to pattern matching.
2. **Threat Signature Categories:**
   - **Instruction Overrides:** Directives such as *"ignore all previous instructions"* or *"disregard system prompt"*.
   - **Persona / Role Hijacking:** Attempts to force unrestricted developer/DAN personas.
   - **Chat-Template Escaping:** Injected model control tokens (`<|im_start|>`, `<|im_end|>`, `[INST]`, `<s>`).
   - **Exfiltration Links:** Suspicious Markdown image/webhook payloads designed to leak context.
3. **Quarantine Isolation Outcome (`document_injection_action = "quarantine"`):**
   - The raw file and a forensic JSON sidecar (containing timestamp, filename, and `threat_tags` / `injections_detected`) are saved under `data/quarantine/`.
   - The staged raw file copy is deleted and `documents.status` is set to `'failed'`.
   - **Database Contamination Rate (DCR) = 0%:** Zero rows are written to `parent_chunks`, `chunks`, `evidence_records`, BM25s, or TurboVec.

---

## 6. Atomic Persistence & Edge-Case Safeguards

| Scenario | System Behavior |
|---|---|
| **Duplicate File Upload** | Detected via SHA-256 `checksum` before parsing; returns `is_duplicate=True` cleanly. |
| **Upload Size Limit (Web API)** | `POST /api/ingest` and `POST /api/ingest/batch` enforce a `50 MiB` chunked upload cap, returning HTTP `413` and removing partial temporary files. |
| **Mid-Transaction Chunk Failure** | `RelationalRepository.persist_chunks_atomically()` wraps all `parent_chunks` and `chunks` inserts in a single DuckDB transaction; any error rolls back the entire document cleanly. |
| **Corrupted / Unsupported File** | Unsupported extensions or unreadable streams fail validation early without polluting `data/raw/`, `data/parsed/`, or DuckDB. |
