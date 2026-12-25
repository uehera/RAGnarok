# Retrieval, Fusion & Reranking Subsystem

RAGnarok's **Retrieval Subsystem** (`src/ragnarok/retrieval/`) combines **Tantivy** lexical search, **USearch INT8** semantic search, **query-aware document filtering**, **weighted RRF**, optional **Self-RAG / Multi-Hop**, and **FlashRank ONNX Cross-Encoder reranking**.

> [!NOTE]
> **RAES Decision:** With `raes.locked = true` and `raes.enabled = false`, retrieval runs exclusively on **`tantivy_usearch`** (`Tantivy + USearch INT8`) in production. The `legacy` (`BM25s + TurboVec`) branch is only used in isolated `RAES-OPT` research runs.

---

## 1. Retrieval Pipeline Flow

```mermaid
flowchart TD
    Q["Validated Query"] --> FLT["1. Query-Aware Doc Filter<br/>extract_document_filters()"]
    FLT --> MOD{"Strategy"}
    MOD -- "lexical / bm25" --> TAN["TantivyLexicalIndex.search()"]
    MOD -- "dense" --> USR["USearchDenseIndex.search()"]
    MOD -- "hybrid (default)" --> PAR["Parallel Fanout:<br/>Tantivy + USearch INT8"]
    PAR --> RRF["2. Weighted RRF (k=60)<br/>infer_rrf_query_weights() + reciprocal_rank_fusion()"]
    TAN & USR & RRF --> MH{"multi_hop?"}
    MH -- "Yes" --> MHP["run_multihop_search()<br/>Clause Split + Hop-2 Bridge"]
    MH -- "No" --> RNK
    MHP --> RNK["3. FlashRank Reranker<br/>ms-marco-TinyBERT-L-2-v2 (top_n=15 → top_k=10)"]
    RNK --> OUT["Ranked ChildResultCandidate List"]
```

---

## 2. Key Retrieval Enhancements

| Feature | Module | How It Improves Quality |
|---|---|---|
| **Query-Aware Doc Filtering** | `pipeline.py` (`extract_document_filters`) | Detects explicit filenames mentioned in the query (e.g., `compare fileA.csv and fileB.json`) and scopes candidate allowlists to those documents. |
| **Weighted RRF** | `fusion.py` (`infer_rrf_query_weights`, `reciprocal_rank_fusion`) | Dynamically boosts lexical weight for identifier/code/exact-term queries and dense weight for conceptual queries (`k=60`). |
| **Self-RAG Gate** | `self_rag.py` (`SelfRagGate`) | Opt-in gate (`--self-rag`) emitting `RETRIEVE` vs. `DIRECT_GENERATE`. |
| **Multi-Hop Search** | `multihop.py` (`run_multihop_search`) | Decomposes compound clauses (`decompose_multihop_clauses`), extracts Hop-1 entity/temporal bridge terms, and merges Hop-1 + Hop-2 candidates (`fuse_multihop_candidates`). |
| **FlashRank Reranking** | `reranker.py` (`FlashRankCrossEncoder`) | CPU-optimized ONNX cross-encoder (`ms-marco-TinyBERT-L-2-v2`, warm `p50 ~99 ms` end-to-end pre-generation). Toggleable via `--no-rerank` / `/rerank off` when exact identifier matching is preferred. |
