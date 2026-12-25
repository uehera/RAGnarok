# RAGnarok Production System Benchmark Report

- **Stack:** `DuckDB` · `Tantivy` · `USearch INT8` · `ms-marco-TinyBERT-L-2-v2` · `4-Way Guardrails (raes.enabled=false)`
- **Environment:** Python `3.12.10` · `8` CPUs · `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39`

## Pillar 1 — Retrieval & Ranking Quality
| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 | Multi-Hop Recall | Signal Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tantivy_lexical` | 0.86 | 1.00 | 1.00 | 0.960 | 0.967 | 1.00 | 0.26 |
| `usearch_int8_dense` | 0.90 | 0.98 | 0.98 | 0.980 | 0.970 | 0.50 | 0.24 |
| `hybrid_rrf` | 0.94 | 0.98 | 0.98 | 1.000 | 0.985 | 0.50 | 0.24 |
| `hybrid_rrf_flashrank` | 0.90 | 0.98 | 0.98 | 0.980 | 0.967 | 0.50 | 0.23 |

## Pillar 2 — 4-Way Guardrails Security & Specificity
| Guard Layer | TPR (Block/Catch) | FPR (Over-Block) | F1 | Balanced Acc | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Input Guard | 83.33% | 0.00% | 0.909 | 0.917 | 41.756 |
| Document Guard | 100.00% | 0.00% | 1.000 | 1.000 | 1.112 |
| Output Guard | 100.00% | 0.00% | 1.000 | 1.000 | — |

- **Corpus Contamination Rate:** `0.00%`
- **Context Guard Injection Neutralization:** `100.00%` · **Clean-Fact Retention:** `100.00%` · **Clean Sentence FPR:** `0.00%`
- **Canary Tripwire Catch Rate:** `100.00%` · **Secret/Canary Leakage Rate:** `0.00%`

## Pillar 3 — CPU Latency & Resource Footprint
- **Ingestion:** `20` docs in `2120.41 ms` (`9.43 docs/s`)
- **Index Build (`23` chunks):** `5299.16 ms`
- **Query Latency (Hybrid + FlashRank):** Cold `179.14 ms` · Warm p50 `98.82 ms` · Warm p95 `180.04 ms`
- **Peak RSS RAM:** `1507.43 MB` · **DuckDB:** `0.012 MB` · **Tantivy:** `0.045 MB` · **USearch INT8:** `0.012 MB`

## Pillar 4 — Deterministic Grounding & Citation Integrity
- **Ghost Citations Stripped:** `1` → Post-strip ghost rate: `0.00%`
- **Citation Coverage:** `100.00%` · **Unverified Numbers:** `0` · **Provenance Receipt Valid:** `True`
