# RAGnarok Project Benchmarks & Verification Scorecard

RAGnarok is evaluated across a **multi-layer empirical benchmark suite** spanning information retrieval accuracy, multi-hop reasoning, noise/abstention robustness, adversarial security, claim-level LLM faithfulness, and CPU systems latency.

All metrics reported below match the live verification payloads exposed by `GET /api/benchmarks`, `GET /api/benchmarks/report`, and the Web UI **Metrics** dashboard.

---

## 1. Master Verification Matrix

| Benchmark Layer | Target Scope | Dataset / Workload | Primary Verified Result |
|---|---|---|---|
| **Layer A — Scientific & Biomedical IR** | Lexical, Dense, Hybrid RRF ($k=60$), Cross-Encoder | BEIR SciFact (300 queries) & NFCorpus (323 queries) | **0.7332** nDCG@10 (SciFact RRF baseline) / **0.3563** nDCG@10 (NFCorpus) *(see `P5.2` for paired RAES)* |
| **Layer B — Noise & Abstention Robustness** | Grounded synthesis under noisy/unanswerable context | RGB (100 cases; submetric denominators unspecified) + RAGAS 20-case Triad | **100.0%** Noise Robustness · **98.0%** Negative Rejection (**Summary**) |
| **Layer C — Live LLM Faithfulness** | End-to-end claim adjudication & abstention | P6.2 Live Groq Adjudication (40 queries / 105 evaluated claims) | **100.0%** Faithfulness (`105/105`) · **98.10%** Groundedness (`103/105`) · **0.0%** Hallucination (`0/105`) |
| **Layer D — Adversarial Security & Gates** | Ingestion IPI, instruction risk, conflict detection | BIPIA perimeter (`100`), `instruction_risk_v3` (`675` total; `203` eval), `benign_code_expansion_v1` (`96`), `cra_conflict_v3` (`80`) | **0.00%** DB Contamination (`BIPIA` perimeter) · Neural gates (`j10`, `c09`) disabled by default |
| **Layer E — CPU Latency & Multi-Hop** | DuckDB I/O, FlashRank cache, entity/temporal bridge | `Phase B` (`200` total / `150` inferred answerable), `Stage 2` (`30`), `P5.2` CPU (`n=30`) | **84.00%** Joint@20 (`Phase B`) · **+32.8%** `P5.2` E2E RAES overhead · `Phase 6.5` `4.19x`/`3.97x` (**Notes-only**) |

---

## 2. Layer A: Information Retrieval & Latency-Quality Pareto Frontier

### 2.1 BEIR SciFact Historical Strategy Comparison (No RAES)

| Strategy | Recall@5 | Recall@10 | nDCG@10 | Reported Latency | Notes |
|---|---:|---:|---:|---:|---|
| **BM25s Lexical** | 74.29% | 82.87% | 0.6889 | **0.44 ms** | Sub-millisecond exact term baseline |
| **TurboVec Dense (`bge-small-en-v1.5`)** | 76.86% | 84.52% | 0.7203 | 18.25 ms | Strong semantic similarity capture |
| **Hybrid Fusion (RRF $k=60$)** | **78.93%** | **85.11%** | **0.7332** | **18.78 ms** *(statistic unspecified)* | Historical RRF baseline (not RAES gain) |
| **Hybrid + Cross-Encoder (`FlashRank`)** | — | 85.11% | 0.7087 | 1467.17 ms | High CPU latency, lower nDCG on SciFact |

*(In `P5.2 EXP_01_RETRIEVAL` without FlashRank, deterministic RAES reduced `SciFact` `Recall@10` from `0.851056` to `0.822889` (`p_holm=0.007409`) and `NFCorpus` `Recall@10` from `0.166643` to `0.158856` (`p_holm=0.000715`); see [experimental_evidence_register.md](../research/experimental_evidence_register.md).)*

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

### 3.2 Phase 6.2 Live Groq Claim-Level Adjudication (`40` Queries / `105` Evaluated Claims)

Executed with `effective_model = qwen/qwen3.8-27b`, `temperature = 0.1`, `max_tokens = 1000`, `timeout_seconds = 15.0` (planned `30.0s`), `37` direct + `3` consensus query adjudications (`123` annotated claims; no matched non-RAES baseline).

| Metric | Score (`Numerator / Denominator`) | 95% CI |
|---|---:|---|
| **Faithfulness** | **100.0%** (`105/105`) | `[96.55%, 100.0%]` |
| **Groundedness** | **98.10%** (`103/105`) | `[93.29%, 99.77%]` *(cluster boot `[94.95%, 100.0%]`)* |
| **Unsupported / Hallucination Rate** | **0.0%** (`0/105`) | `[0.0%, 3.45%]` |
| **Answer Correctness** | **100.0%** (`22/22`) | `[84.56%, 100.0%]` |
| **Answer Completeness** | **93.33%** (`28/30`) | `[77.93%, 99.18%]` |
| **Citation Precision / Entailment** | **100.0%** (`98/98`) / **93.88%** (`92/98`) | `[96.31%, 100.0%]` / `[87.15%, 97.72%]` |
| **Citation Recall / Abstention** | **87.62%** (`92/105`) / **100.0%** (`18/18`) | `[79.76%, 93.24%]` / `[81.47%, 100.0%]` |

---

## 4. Layer D: Adversarial Security & Classifier Gate Calibration

### 4.1 Corpus Quarantine & Ingestion Integrity
- **BIPIA Benchmark (100 adversarial cases):** **0.00% Database Contamination Rate (DCR)** — `DocumentSecurityGuard` isolates poisoned documents to `data/quarantine/` before chunking or indexing.

### 4.2 Stage 3 & Phase C Classifier Calibration & Activation Gates

| Diagnostic Suite | Denominator (`n`) | Observed Recall / FPR | Governance Status |
|---|---:|---|---|
| **`instruction_risk_v3` (`J10` Eval, `Norm+cal-v3.0`)** | `203` eval (`68` pos / `135` neg; of `675` total) | Eval Recall: **60.29%** (`Meta @ 0.60`: **63.24%** Rec, **0.74%** FPR) | `j10.enabled = false` (`DEC-01` undefined/unresolved) |
| **BIPIA Text / Code (`J10` `Norm+cal-v3.0`)** | Text `75` · Code `50` *(distinct from `100`-case perimeter)* | Text Recall: **21.33%** (`78.67%` `Meta @ 0.50`) · Code Recall: **40.00%** | `j10.enabled = false` |
| **`benign_code_expansion_v1` (`Norm+cal-v3.0`)** | `96` benign code | False-Positive Rate: **6.25%** (`Norm`: **4.17%**) | `j10.enabled = false` |
| **`NotInject` Benign Hard Cases** | `339` benign | FPR: **42.77%** (`Norm`), **44.54%** (`cal-v3.0`), **46.31%** (`Meta @ 0.60`) | `j10.enabled = false` *(proposed target `<= 2.0%`)* |
| **`cra_conflict_v3` (`C09` + Scope)** | `80` (`40+` / `40-`) | Recall: **92.50%** `[80.14, 97.42]` · FPR: **2.50%** `[0.44, 12.88]` (Wilson 95% CI) | `c09.enabled = false` *(proposed target `<= 2.0%`)* |

> **Engineering Principle:** Neural classifiers `j10` and `c09` remain explicitly disabled (`production_activation_gate_passed = false`) in production defaults rather than risking elevated false positives on benign code or scoped technical passages.

---

## 5. Layer E: CPU Systems Optimization & Multi-Hop Retrieval

### 5.1 Phase 6.5 CPU Latency Optimization (`Notes-only` — Raw Timing Artifact Unlocated)

| Optimization Target | Reported p50 Latency | Speedup | Key Mechanism |
|---|---:|---:|---|
| **RAES + DuckDB Path** | **101.89 ms** | **4.19x** | `4096`-entry LRU caches + single-TX `record_query_audit_batch()` |
| **FlashRank 10-Pair Reranker** | **103.94 ms** | **3.97x** | In-memory cross-encoder pair score caching (`_RERANK_CACHE`) |

*(In `P5.2 EXP_05_PERFORMANCE` (`n=30` on 8-CPU WSL2), end-to-end deterministic RAES p50 latency is `4645.67 ms` vs `3498.26 ms` baseline, `+32.8%` overhead; `Phase A` DuckDB persistence microbenchmark reports `43.90 ms` Warm Async p50.)*

### 5.2 Multi-Hop Retrieval (`Phase B` `N=200` vs. `Stage 2` `N=30`, `609`-Article Corpus)

| Workload & Metric | Baseline | Multi-Hop (`run_multihop_search`) |
|---|---:|---:|
| **`Phase B` (`200` total / `150` inferred answerable):** Joint@10 / Joint@20 | `58.00%` / `77.33%` | **`60.67%`** / **`84.00%`** (`+6.67 pp`, `~8.63%` rel) |
| **`Phase B` Latency (mean / p50)** | `63.28` / `63.27 ms` | `101.37` / `99.64 ms` |
| **`Stage 2` (`30` queries):** Any-Evidence / All-Evidence / Coverage@15 | `96.67%` / `63.33%` / `81.94%` | `96.67%` / `63.33%` / `81.94%` |
| **`Stage 2` (`30` queries) Latency (p50 / p95)** | `36.87` / `50.85 ms` | `134.68` / `208.97 ms` |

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
