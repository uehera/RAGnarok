# Hybrid, Multi-Hop Retrieval & Reranking

RAGnarok's **Retrieval Subsystem** (`src/ragnarok/retrieval/`) locates relevant child chunks for a query using a combination of exact keyword search (**BM25s**), semantic vector similarity (**TurboVec**), **Reciprocal Rank Fusion (RRF)**, optional **Multi-Hop Bridge Search**, and **FlashRank ONNX Cross-Encoder Reranking**.

---

## 1. Retrieval Pipeline Overview

```mermaid
flowchart TD
    Q["Validated Query + Strategy<br>(from InputGuard)"] --> PRE{"Pre-Retrieval Gates<br>(Opt-In)"}

    PRE -- "self_rag=true" --> SR{"SelfRagGate<br>DIRECT_GENERATE vs RETRIEVE"}
    SR -- "DIRECT_GENERATE" --> DIRECT["Skip Retrieval<br>(direct_parametric mode)"]
    SR -- "RETRIEVE" --> RW["Optional QueryRewriter<br>(when query_rewriting.enabled)"]

    PRE -- "Default (self_rag=false)" --> DOCF["extract_document_filter()<br>(Detects Explicit Filename in Query)"]
    RW --> DOCF

    DOCF --> HOP{"multi_hop Enabled?"}
    HOP -- "False (Default)" --> STRAT["Single-Hop Search<br>(hybrid | dense | bm25)"]
    HOP -- "True" --> MH["run_multihop_search()<br>1. Decompose Clauses<br>2. Hop-1 Search<br>3. Extract Bridge + Temporal Anchors<br>4. Hop-2 Search & RRF Merge"]

    subgraph HybridEngine["Parallel Hybrid Search (HybridFusionService)"]
        direction LR
        BM["LexicalSearcher (BM25s)<br>ThreadPoolExecutor"] --> RRF["Reciprocal Rank Fusion<br>score = sum(1 / (60 + rank))"]
        TV["DenseSearcher (TurboVec 384-d)<br>ThreadPoolExecutor"] --> RRF
    end

    STRAT --> HybridEngine
    MH --> HybridEngine

    HybridEngine --> FILT["Document Scope Filter<br>+ Child Fallback (if needed)"]
    FILT --> RERANK{"rerank=true &<br>reranking.enabled?"}
    RERANK -- "True (Default)" --> CE["FlashRankCrossEncoder<br>ms-marco-MiniLM-L-12-v2<br>(top_n=15 -> top_k=10)"]
    RERANK -- "False" --> OUT["Ranked ChildResultCandidates"]
    CE --> OUT
```

---

## 2. Pre-Retrieval Routing & Query Handling

| Component | Module | Default State | Purpose |
|---|---|---|---|
| **Self-RAG Gate** | `self_rag.py` (`SelfRagGate`) | `enabled = false` (opt-in `--self-rag` / UI toggle) | Classifies whether a query is purely parametric (`DIRECT_GENERATE`, e.g., simple math/definitions) or requires corpus retrieval (`RETRIEVE`). |
| **Query Rewriter** | `rewriter.py` (`QueryRewriter`) | `enabled = false` | Optionally rewrites ambiguous conversational queries before search when enabled in `config.toml`. |
| **Adaptive Router** | `router.py` | `enabled = true`, `default_strategy = "hybrid"` | Routes retrieval to `"hybrid"`, `"dense"`, or `"bm25"`/`"lexical"`. |
| **Document Auto-Filter** | `pipeline.py` (`extract_document_filter`) | Automatic | Scans cached document filenames once per query; if the user explicitly names a document or stem (`len > 4`), narrows retrieval scope to that document. |

---

## 3. Search Modalities & Reciprocal Rank Fusion

Neither sparse keyword search nor dense embeddings alone covers every query pattern:
- **BM25s (`LexicalSearcher`):** Excels at exact symbols, acronyms, configuration keys, error codes, and proper nouns, but misses paraphrased concepts.
- **TurboVec (`DenseSearcher`):** Excels at semantic meaning and synonyms via `384`-d cosine similarity (`BAAI/bge-small-en-v1.5`), but can miss exact alphanumeric identifiers.

### 3.1 Parallel Hybrid Execution (`HybridFusionService`)
When `strategy == "hybrid"`, `HybridFusionService` (`src/ragnarok/retrieval/fusion.py`) dispatches `LexicalSearcher.search()` and `DenseSearcher.search()` concurrently via `ThreadPoolExecutor` and fuses both ranked lists using **Reciprocal Rank Fusion (RRF)**:

$$\text{RRF}(d) = \sum_{r \in \{\text{lexical}, \text{dense}\}} \frac{1}{k + \text{rank}_r(d)}$$

- **Why RRF ($k = 60$) instead of score addition:** BM25 produces unbounded positive floats while cosine similarity lies in $[-1, 1]$. RRF combines **rank positions** rather than raw magnitudes, requiring zero fragile weight tuning and naturally boosting documents ranked highly by both engines.
- **Explicit Degradation Telemetry:** If one index is unavailable on disk (e.g., dense index missing when `strategy == "hybrid"` or `"dense"`), `retrieve_and_assemble_context()` logs a warning and falls back cleanly to the available searcher rather than failing silently.
- **Mtime Index Caching:** Loaded `LexicalIndex` and `DenseIndex` instances are cached in `_INDEX_CACHE` keyed by directory modification timestamps (`_dir_signature`), avoiding repeated disk reads on warm queries while reloading immediately after re-indexing.

---

## 4. Multi-Hop Bridge Retrieval (`run_multihop_search`)

Single-shot retrieval often misses answers split across multiple documents (for example, *Document A* links *Project Atlas* to *Lead Engineer X*, and *Document B* records *Lead Engineer X*'s launch date).

When `multi_hop=true` (`--multi-hop` in CLI, `/multihop on` in REPL, or the UI Multi-Hop toggle), `src/ragnarok/retrieval/multihop.py` runs a deterministic two-hop bridge pipeline:

1. **Clause Decomposition (`decompose_multihop_clauses`):** Splits compound questions into focused Hop-1 sub-queries.
2. **Hop-1 Retrieval:** Executes `search_fn(subquery, per_hop_k)` for each clause.
3. **Bridge & Temporal Extraction:**
   - `extract_bridge_terms()` mines salient entity phrases from top Hop-1 passages (`max_terms=4`).
   - If `is_temporal_query()` matches, `extract_temporal_anchors()` extracts dates, years, and version anchors (`max_terms=3`).
4. **Hop-2 Bridge Query & Diverse RRF Fusion:** Runs a combined bridge query (`query + anchors`) and merges Hop-1 and Hop-2 lists while enforcing `multi_hop_max_per_doc` diversity so one document cannot crowd out cross-document evidence.

---

## 5. Cross-Encoder Reranking & Fallback Safety

### 5.1 CPU-Optimized Reranking (`FlashRankCrossEncoder`)
After fusion, `rerank_candidates()` (`src/ragnarok/retrieval/reranker.py`) optionally re-scores `(query, child_content)` pairs with **FlashRank** (`ms-marco-MiniLM-L-12-v2`, ONNX):

| Setting (`config.toml` `[reranking]`) | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Enables cross-encoder reranking by default (overridable per request with `rerank=false` / `--no-rerank`). |
| `model` | `ms-marco-MiniLM-L-12-v2` | Compact ONNX cross-encoder cached under `models/ms-marco-MiniLM-L-12-v2`. |
| `top_n` | `15` | Number of top RRF candidates passed into the cross-encoder. |
| `top_k` | `10` | Final ranked child candidates forwarded to parent expansion and RAES. |

- **Score Caching & Failure Tolerance:** Pair scores are cached in memory (`_RERANK_CACHE`) to accelerate repeated/warm queries; if the reranker raises an unexpected error, `rerank_candidates()` logs a warning and falls back cleanly to the RRF ranking order.

### 5.2 Document-Filter Fallback Integrity
When `doc_filter` is active and post-RRF filtering yields fewer than `top_k` chunks for the matched `document_id`, `retrieve_and_assemble_context()` pulls remaining child chunks for that document directly from DuckDB (`ChildResultCandidate(content=..., fusion_score=0.01, fusion_rank=...)`), ensuring targeted single-document queries never lose relevant passages.
