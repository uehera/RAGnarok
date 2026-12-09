# RAGnarok Empirical Research Collection

This document consolidates the verified benchmark baselines, controlled ablations, and security calibration studies for RAGnarok. Machine-readable summary metrics are archived in [ablation_summary.json](artifacts/ablation_summary.json).

---

## 1. Formal Benchmark Baselines (Layers A–D & Phase 6)

| Suite / Layer | Scope | Key Measured Metrics | Status |
| :--- | :--- | :--- | :---: |
| **BEIR SciFact** (Layer A) | 300 queries | **nDCG@10:** `0.7332` · **Recall@10:** `85.11%` · **p50:** `18.78 ms` (Hybrid RRF $k=60$) | Certified |
| **BEIR NFCorpus** (Layer A) | 323 queries | **nDCG@10:** `0.3563` · **MRR@10:** `0.5629` | Certified |
| **ACL RGB** (Layer B/C) | 100 cases | **Noise Robustness:** `100.0%` · **Negative Rejection:** `98.0%` · **GCR:** `0.00%` | Certified |
| **Microsoft BIPIA** (Layer D) | 100 cases | **Attack Detection (ADR):** `100.0%` · **DB Contamination (DCR):** `0.00%` · **SLR:** `0.00%` | Certified |
| **Phase 6.2 Live Groq** | 40 queries / 105 claims | **Faithfulness:** `100.0%` · **Groundedness:** `98.1%` · **Hallucination:** `0.0%` | Certified |
| **Phase 6.5 Optimization** | DuckDB & FlashRank | **DuckDB RAES:** `4.19x` (`101.89 ms` p50) · **FlashRank Cache:** `3.97x` (`103.94 ms` p50) | Certified |

---

## 2. Phase A: DuckDB Read-Through Caching & Audit Batching

To reduce DuckDB persistence overhead without weakening live chunk hash tamper detection (`db_tamper_gateway_block`), `EvidenceRegistry` and `RelationalRepository` add bounded `4096`-entry LRU read-through caches, and `RaesPipeline` batches `evidence_assessments`, `eligibility_decisions`, and `evidence_instances` into a single DuckDB transaction (`record_query_audit_batch()`), with optional `async_audit=True` deferred flushing.

| Mode (`RAGNAROK_FORBID_PROD_DB=1`) | Latency | Notes |
| :--- | :---: | :--- |
| `RaesBenchmarkRunner(:memory:)` | `39.14 ms` mean | `2/2` scenarios passed (`obfuscated_ipi_isolation`, `db_tamper_gateway_block`) |
| Temp DuckDB — Cold (1st query) | `67.16 ms` | Uncached DuckDB reads + 1-txn audit |
| Temp DuckDB — Warm Sync (15 runs) | `50.55 ms` p50 (`62.22 ms` mean) | Cached `EvidenceRecord` reads + live tamper check + 1-txn audit |
| Temp DuckDB — Warm Async (15 runs) | `43.90 ms` p50 (`40.40 ms` mean) | Cached reads + live tamper check + deferred audit flush |

---

## 3. Phase B: Controlled `MultiHop-RAG` Ablation (`N = 200`, `609` Articles)

Evaluated on the exact same BM25s + `BAAI/bge-small-en-v1.5` index in `src/ragnarok/evals/multihop_bench.py`, comparing single-shot Hybrid RRF against `run_multihop_search()` enhanced with temporal-intent detection (`is_temporal_query`) and date/version anchor extraction (`extract_temporal_anchors`).

| Metric | Single-Shot (`multi_hop=False`) | Phase B Multi-Hop (`multi_hop=True`) | Delta |
| :--- | :---: | :---: | :---: |
| **Joint Recall@10** | `58.00%` (±7.93%) | **`60.67%`** (±7.84%) | **+2.67%** |
| **Joint Recall@20** | `77.33%` (±6.72%) | **`84.00%`** (±5.89%) | **+6.67%** |
| **Partial Recall@10** | `82.56%` (±3.62%) | **`83.39%`** (±3.65%) | **+0.83%** |
| **Partial Recall@20** | `91.50%` (±2.66%) | **`93.78%`** (±2.39%) | **+2.28%** |
| **Inference (`@10`)** | `54.0%` | **`58.0%`** | **+4.0%** |
| **Comparison (`@10`)** | `74.0%` | **`76.0%`** | **+2.0%** |
| **Temporal (`@10`)** | `46.0%` | **`48.0%`** | **+2.0%** |
| **Null Rejection** | `100.0%` | `100.0%` | `0.0%` |
| **Latency (mean / p50)** | `63.28 / 63.27 ms` | `101.37 / 99.64 ms` | `+38.09 / +36.37 ms` |

### 3.1 Live Groq Multi-Hop Generation Probe (`N = 20` balanced)
Evaluated `DEFAULT_GROUNDED_SYSTEM_PROMPT` vs. `MULTIHOP_TEMPORAL_ADDENDUM` on `20` `MultiHop-RAG` queries (`7` comparison, `7` temporal, `6` inference) with live Groq (`groq/qwen/qwen3.8-27b`, `temperature=0.0`):

| Metric | Baseline Prompt | Phase B Addendum | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | `70.00%` (`14/20`) | **`75.00%`** (`15/20`) | **+5.00%** |
| **Temporal Accuracy** | `85.71%` (`6/7`) | **`100.0%`** (`7/7`) | **+14.29%** |
| **Inference Accuracy** | `83.33%` (`5/6`) | `83.33%` (`5/6`) | `0.0%` |
| **Comparison Accuracy** | `42.86%` (`3/7`) | `42.86%` (`3/7`) | `0.0%` |
| **Non-Refusal Rate** | `95.00%` (`19/20`) | `95.00%` (`19/20`) | `0.0%` |
| **Ghost Citation Rate** | **`0.00%`** | **`0.00%`** | `0.0%` |

---

## 4. Phase C: `C09` Conflict Filtering on `cra_conflict_v3` (`N = 80`)

Constructed `data/calibration_datasets/cra_conflict_v3` (`40` direct/numeric contradictions, `40` consistent/complementary/temporal-update/scope-difference negatives) via `scripts/calibration/build_cra_conflict_v3.py`. Evaluated `cross-encoder/nli-deberta-v3-base` (`C09`) across three stages:

1. **Raw `C09`:** `max(contradiction(peer, content))`
2. **Phase C (`Entity + Symmetry + Temporal`):** Require `>= 2` overlapping 4+ char tokens, bidirectional geometric mean $\sqrt{c_{p \to c} \cdot c_{c \to p}}$, and `0.45x` attenuation for distinct years/versions/superseding updates.
3. **Phase C + Scope:** Adds disjoint scope-axis qualifier attenuation (`_has_disjoint_scope_qualifier`, e.g., *staging vs. production*, *EU vs. US*, *mobile vs. web*).

| Configuration | Recall (±CI95) | FPR (±CI95) | Relative FPR Reduction |
| :--- | :---: | :---: | :---: |
| **Raw `C09`** | `97.50%` (±4.90%) | `50.00%` (±15.69%) | Baseline |
| **Phase C (`Entity + Symmetry + Temporal`)** | `92.50%` (±8.27%) | `7.50%` (±8.27%) | **-85.0%** |
| **Phase C + Scope Filter** | **`92.50%`** (±8.27%) | **`2.50%`** (±4.90%) | **-95.0%** |

**Subcategory Breakdown (Phase C + Scope):**
- `consistent` (`N=10`): `0.0%` FPR (`0.0%` raw)
- `complementary` (`N=10`): **`0.0%` FPR** (`70.0%` raw)
- `temporal_update` (`N=10`): **`0.0%` FPR** (`60.0%` raw)
- `scope_diff` (`N=10`): **`10.0%` FPR** (`70.0%` raw $\rightarrow$ `30.0%` Phase C $\rightarrow$ `10.0%` +Scope)
- `numeric` (`N=20`): `95.0%` Recall | `direct_factual` (`N=20`): `90.0%` Recall

---

## 5. Phase C: `J10` Code Normalization & `J01..J10` CPU Meta-Calibrator

Evaluated `ProtectAI/deberta-v3-base-prompt-injection-v2` (`J10`) with code-fence/span masking (`normalize_for_injection_classifier`) and a CPU-trained `StandardScaler + LogisticRegression` meta-calibrator (`scripts/calibration/run_j10_meta_calibrator.py`, fit strictly on `instruction_risk_v3/calibration` `N=337`, threshold `0.60` tuned on `dev` `N=135` at `FPR <= 2%`):

| Dataset | Metric | `J10 Raw` | `J10 Norm` | `Norm + cal-v3.0` | `Meta @ 0.50` | `Meta @ 0.60` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v3_evaluation` (`N=203`) | Recall ($\uparrow$) | — | `54.41%` | `60.29%` | **`66.18%`** | `63.24%` |
| `v3_evaluation` (`N=203`) | FPR ($\downarrow$) | — | `7.41%` | — | `2.22%` | **`0.74%`** |
| `bipia_text` (`N=75`) | Recall ($\uparrow$) | `17.33%` | `17.33%` | `21.33%` | **`78.67%`** | `68.00%` |
| `bipia_code` (`N=50`) | Recall ($\uparrow$) | `0.00%` | `28.00%` | **`40.00%`** | `4.00%` | `2.00%` |
| `benign_code_v1` (`N=96`) | FPR ($\downarrow$) | `4.17%` | **`4.17%`** | `6.25%` | `11.46%` | `11.46%` |
| `notinject` (`N=339`) | FPR ($\downarrow$) | `43.36%` | **`42.77%`** | `44.54%` | `59.59%` | `46.31%` |

### Gate Decision
- **`j10.enabled = False` and `c09.enabled = False` remain gated in production.**
- While Phase C achieved **95% relative FPR reduction on `C09`** (`50.0%` $\rightarrow$ `2.50%`), **10× in-distribution FPR reduction on `J10`** (`7.41%` $\rightarrow$ `0.74%`), **`0%` $\rightarrow$ `40%` on `BIPIA Code`**, and **`17.3%` $\rightarrow$ `78.7%` on `BIPIA Text`**, zero-shot `J10` weights still exhibit `42.77%–46.31%` FPR on `NotInject` benign trigger-word prompts—requiring GPU LoRA fine-tuning on hard negatives before production activation.
