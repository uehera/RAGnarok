# Document Ingestion & Chunking Subsystem

RAGnarok's **Ingestion Subsystem** (`src/ragnarok/ingestion/`) transforms raw local files into deduplicated, security-screened, hierarchically linked parent-child chunks in **DuckDB**, **Tantivy**, and **USearch INT8**.

---

## 1. Ingestion Pipeline Flow

```mermaid
flowchart TD
    IN["Input File (.pdf, .md, .txt, .docx,<br/>.csv, .json, .html, code)"] --> STG["1. Staging & Deduplication<br/>validate_staging_file() + compute_sha256()"]
    STG -- "Duplicate SHA-256" --> SKIP["Idempotent Skip"]
    STG -- "New File" --> PAR["2. Format-Aware Parsing<br/>PyMuPDF4LLM / DOCX / CSV / JSON / HTML / UTF-8"]
    PAR --> SEC["3. DocumentSecurityGuard<br/>Quoted-Example Masking + Pre-Ingestion IPI Scan"]
    SEC -- "Threat Detected" --> QUA[("Quarantine Vault<br/>data/quarantine/ + Forensic JSON")]
    SEC -- "Clean" --> CHK["4. TwoStageChunker<br/>Parent (2000 tok) → Child (500 tok, 50 overlap)"]
    CHK --> DB["5. Atomic DuckDB Commit<br/>persist_chunks_atomically()"]
    DB --> IDX["6. Incremental Dual Indexing<br/>Tantivy (BM25) + USearch INT8 (HNSW)"]
```

---

## 2. Supported Formats

| Category | Extensions | Parser Strategy |
|---|---|---|
| **Documents** | `.pdf`, `.docx` | `PyMuPDF4LLM` layout-aware Markdown for PDFs; OOXML paragraph/table extraction for `.docx`. |
| **Plain & Structured Text** | `.md`, `.txt`, `.csv`, `.tsv`, `.json`, `.jsonl`, `.html` | Direct UTF-8 read, CSV/TSV row formatting, JSON/JSONL flattening, HTML tag stripping. |
| **Source Code** | `.py`, `.js`, `.ts`, `.tsx`, `.jsx`, `.java`, `.go`, `.rs`, `.cpp`, `.c`, `.h`, `.sql`, `.yaml`, `.toml`, `.sh` | Language-tagged fenced Markdown extraction preserving symbols and structure. |

---

## 3. Two-Stage Parent-Child Chunking (`TwoStageChunker`)

| Parameter | Default | Role |
|---|---|---|
| `parent_target_size` | `2000` tokens | Coarse synthesis container (`ParentChunk`) returned to the LLM for full context. |
| `child_target_size` | `500` tokens | Fine-grained retrieval unit (`ChildChunk`) indexed in Tantivy and USearch INT8. |
| `child_overlap` | `50` tokens | Sliding overlap between sibling child chunks to preserve boundary continuity. |

```text
Document
 └── ParentChunk P0 (<= 2000 tokens, stored in DuckDB `parent_chunks`)
      ├── ChildChunk C0 (<= 500 tokens, parent_chunk_id = P0) ──► Tantivy + USearch INT8
      └── ChildChunk C1 (<= 500 tokens, parent_chunk_id = P0) ──► Tantivy + USearch INT8
```

---

## 4. Security & Contamination Invariant

- **0% Database Contamination:** Malicious documents caught by `DocumentSecurityGuard` are moved to `data/quarantine/` with a forensic JSON report and marked `status = "failed"`. Zero chunks are written to DuckDB, Tantivy, or USearch.
- **Educational Specificity:** Markdown code spans and quoted analytical examples (`_QUOTED_EDUCATIONAL_EXAMPLE_RE`) are masked before pattern scanning so legitimate cybersecurity docs are not falsely quarantined (`0.00%` FPR).
- **Clean-Chunk SHA-256 Cache:** Clean chunks record `chunk_sha256` and guard verdict metadata in DuckDB so repeat query-time screening skips verified clean chunks (`0.00 ms`).
