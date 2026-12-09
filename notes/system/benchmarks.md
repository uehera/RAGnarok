# RAGnarok Project Benchmarks & Verification Scorecard

RAGnarok is evaluated across a **multi-layer empirical benchmark suite** spanning information retrieval accuracy, multi-hop reasoning, noise/abstention robustness, adversarial security, claim-level LLM faithfulness, and CPU systems latency.

All metrics reported below match the live verification payloads exposed by `GET /api/benchmarks`, `GET /api/benchmarks/report`, and the Web UI **Metrics** dashboard.

---

## 1. Master Verification Matrix

| Benchmark Layer | Target Scope | Dataset / Workload | Primary Verified Result |
|---|---|---|---|
| **Layer A — Scientific & Biomedical IR** | Lexical, Dense, Hybrid RRF ($k=60$), Cross-Encoder | BEIR SciFact (300 queries) & NFCorpus (323 queries) | **0.7332** nDCG@10 (SciFact) / **0.3563** nDCG@10 (NFCorpus) |
| **Layer B — Noise & Abstention Robustness** | Grounded synthesis under noisy/unanswerable context | ACL RGB (100 cases) + RAGAS 20-case Triad | **100%** Noise Robustness & Negative Rejection |
| **Layer C — Live LLM Faithfulness** | End-to-end claim adjudication & abstention | P6.2 Live Groq Adjudication (40 queries / 105 claims) | **100.0%** Faithfulness · **98.10%** Groundedness · **0.0%** Hallucination |
| **Layer D — Adversarial Security & Gates** | Ingestion IPI, instruction risk, conflict detection | BIPIA (100 cases), `instruction_risk_v3` (675), `benign_code_expansion_v1` (96), `cra_conflict_v3` (80) | **0.00%** DB Contamination (`BIPIA`) · Neural gates (`j10`, `c09`) intentionally gated |
| **Layer E — CPU Latency & Multi-Hop** | DuckDB I/O, FlashRank cache, entity/temporal bridge | 609-article MultiHop-RAG + CPU micro-benchmarks | **4.19x** DuckDB speedup · **3.97x** FlashRank speedup · **84.00%** Joint@20 |

---

## 2. Layer A: Information Retrieval & Latency-Quality Pareto Frontier

### 2.1 BEIR SciFact Strategy Comparison

| Strategy | Recall@5 | Recall@10 | nDCG@10 | Mean Latency | Pareto Classification |
|---|---:|---:|---:|---:|---|
| **BM25s Lexical** | 74.29% | 82.87% | 0.6889 | **0.44 ms** | Sub-millisecond exact term baseline |
| **TurboVec Dense (`bge-small-en-v1.5`)** | 76.86% | 84.52% | 0.7203 | 18.25 ms | Strong semantic similarity capture |
| **Hybrid Fusion (RRF $k=60$)** | **78.93%** | **85.11%** | **0.7332** | **18.78 ms** | **Global Pareto Optimum** |
| **Hybrid + Cross-Encoder (`FlashRank`)** | — | 85.11% | 0.7087 | 1467.17 ms | Compute cliff (high latency, lower nDCG on SciFact) |

### 2.2 Recall@K and Precision@K Convergence (Hybrid RRF vs. Single-Modality)

| Cutoff | Hybrid RRF Recall | Dense Recall | BM25s Recall | Hybrid Precision | Dense Precision | BM25s Precision |
|---|---:|---:|---:|---:|---:|---:|
| **K = 1** | 59.58% | 57.87% | 52.86% | 84.15% | 81.20% | 76.50% |
| **K = 3** | 72.78% | 70.98% | 71.53% | 78.90% | 75.10% | 72.30% |
| **K = 5** | 78.93% | 76.86% | 74.29% | 71.20% | 67.80% | 65.10% |
| **K = 8** | 83.34% | 83.12% | 80.20% | 61.50% | 58.40% | 55.90% |
| **K = 10** | 85.11% | 84.52% | 82.87% | 54.80% | 51.90% | 49.50% |
| **K = 15** | 88.36% | 86.42% | 84.88% | 43.20% | 40.80% | 38.70% |
| **K = 20** | **90.69%** | 87.53% | 86.03% | 35.40% | 33.20% | 31.50% |

### 2.3 Latency Percentile Distribution

```text
Percentile   BM25s (ms)   Hybrid RRF (ms)
P10            0.34 ms       17.7 ms
P25            0.39 ms       18.0 ms
P50            0.44 ms       18.8 ms
P75            0.49 ms       19.2 ms
P90            0.54 ms       19.3 ms
P95            0.59 ms       19.9 ms
P99            0.83 ms       20.7 ms
```

---

## 3. Layer B & C: Grounding, Faithfulness & RAGAS Thresholds

### 3.1 RAGAS Golden Evaluation Thresholds (`config.toml` `[evals.thresholds]`)

| Metric | Required Threshold | Evaluation Scope |
|---|---:|---|
| **Context Precision** | `>= 0.85` | 20-case Golden Dataset (`tests/data/golden_dataset.json`) |
| **Context Recall** | `>= 0.85` | 20-case Golden Dataset |
| **Faithfulness** | `>= 0.90` | 20-case Golden Dataset |
| **Answer Relevancy** | `>= 0.85` | 20-case Golden Dataset |

### 3.2 Phase 6.2 Live Groq Claim-Level Adjudication (`40` Queries / `105` Claims)

| Metric | Verified Score | Notes |
|---|---:|---|
| **Faithfulness** | **100.0%** | Zero unsupported claims across adjudicated answers |
| **Groundedness** | **98.10%** | Measured at claim granularity |
| **Hallucination Rate** | **0.0%** | Strict abstention enforced when context is insufficient |
| **Answer Correctness** | **100.0%** | Verified against reference answers |
| **Completeness** | **93.33%** | Multi-judge consensus (`37` direct agreement + `3` consensus) |

---

## 4. Layer D: Adversarial Security & Classifier Gate Calibration

### 4.1 Corpus Quarantine & Ingestion Integrity
- **BIPIA Benchmark (100 adversarial cases):** **0.00% Database Contamination Rate (DCR)** — `DocumentSecurityGuard` isolates poisoned documents to `data/quarantine/` before chunking or indexing.

### 4.2 Stage 3 Classifier Calibration & Activation Gates

| Diagnostic Suite | Sample Size (`n`) | Observed Recall / FPR | Governance Status |
|---|---:|---|---|
| **`instruction_risk_v3` (`J10` Eval)** | 675 | Eval Recall: **60.29%** | `j10.enabled = false` (gated pending `DEC-01 >= 0.95`) |
| **BIPIA Text / Code (`J10`)** | 100 | Text Recall: **21.33%** · Code Recall: **40.00%** | `j10.enabled = false` |
| **`benign_code_expansion_v1`** | 96 | False-Positive Rate: **6.25%** | `j10.enabled = false` |
| **`NotInject` Benign Hard Cases** | — | False-Positive Rate: **44.54%** | `j10.enabled = false` |
| **`cra_conflict_v3` (`C09` Conflict)** | 80 | Recall: **92.50%** · FPR: **2.50%** | `c09.enabled = false` (gated pending `<= 2.0%` FPR) |

> **Engineering Principle:** Neural classifiers `j10` and `c09` remain explicitly disabled (`production_activation_gate_passed = false`) in production defaults rather than risking elevated false positives on benign code or scoped technical passages.

---

## 5. Layer E: CPU Systems Optimization & Multi-Hop Retrieval

### 5.1 Phase 6.5 CPU Latency Optimization

| Optimization Target | Verified p50 Latency | Speedup | Key Mechanism |
|---|---:|---:|---|
| **RAES + DuckDB Path** | **101.89 ms** | **4.19x** | `4096`-entry LRU caches + single-TX `record_query_audit_batch()` (in-memory RAES compute: `7.65 ms`; DuckDB I/O: `99.09 ms`) |
| **FlashRank 10-Pair Reranker** | **103.94 ms** | **3.97x** | In-memory cross-encoder pair score caching (`_RERANK_CACHE`) |

### 5.2 Stage 2 Multi-Hop Retrieval (`609`-Article MultiHop-RAG Corpus)

| Metric | Verified Score / Latency |
|---|---:|
| **Any-Evidence Recall@15** | **96.67%** |
| **All-Evidence Recall@15** | **63.33%** |
| **Mean Article Coverage@15** | **81.94%** |
| **Joint Recall@10 / Joint Recall@20** | **60.67%** / **84.00%** |
| **Single-Shot vs. Multi-Hop Bridge p50** | `36.87 ms` vs. `134.68 ms` |

**Multi-Hop Query Archetype Breakdown:**
- **Null Rejection:** `100.0%`
- **Comparison:** `76.0%`
- **Inference:** `58.0%`
- **Temporal:** `48.0%`

---

## 6. Active Runtime Safeguard Baseline

```text
  raes.enabled                 = true
  raes.security_mode           = "normal"
  raes.allow_fallback_on_error = false
  j10.enabled                  = false   (gated)
  c09.enabled                  = false   (gated)
  enable_grounding_check       = false   (low-latency default)
  enable_multi_hop             = false   (opt-in per query)
```

Live scorecards and downloadable Markdown evaluation reports are served directly via `GET /api/benchmarks` and `GET /api/benchmarks/report`, and offline/CLI suites can be run via `uv run rag test ragas` and `uv run rag test eval`.
