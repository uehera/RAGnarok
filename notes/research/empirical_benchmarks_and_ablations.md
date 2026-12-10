# Empirical Benchmarks and Controlled Ablations

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

Canonical provenance tags (**Run**, **Summary**, **Notes-only**, **Derived**) and exact `bench.zip::` source paths for every table below are tracked in [experimental_evidence_register.md](./experimental_evidence_register.md).

## 1. Historical Baselines, Paired RAES Retrieval (`P5.2`), and Live Adjudication (`P6.2`)

### Table 3.1a — Historical Retrieval, Perimeter, Live Adjudication & Notes-Only Optimization Baselines

| Suite / Layer | Scope & Denominator | Key Measured Metrics | Provenance Status |
|---|---|---|---|
| **BEIR SciFact** (Layer A Baseline) | `300` queries (Hybrid RRF $k=60$, no RAES) | **nDCG@10:** `0.7332` · **Recall@10:** `85.11%` · **Reported latency:** `18.78 ms` *(statistic unspecified)* | **Summary** *(historical baseline, not RAES gain)* |
| **BEIR NFCorpus** (Layer A Baseline) | `323` queries (Hybrid RRF, no RAES) | **nDCG@10:** `0.3563` (**Summary**) · **MRR@10:** `0.5629` (**Notes-only**) | **Summary** / **Notes-only** |
| **RGB** (Layer B/C Perimeter) | `100` cases *(submetric denominators unspecified)* | **Noise Robustness:** `100.0%` · **Negative Rejection:** `98.0%` (**Summary**) · **GCR:** `0.00%` (**Notes-only**) | **Summary** / **Notes-only** |
| **Microsoft BIPIA** (Layer D Perimeter) | `100` cases *(suite-scoped perimeter)* | **ADR:** `100.0%` · **DCR:** `0.00%` (**Summary**) · **SLR:** `0.00%` (**Notes-only**) | **Summary** / **Notes-only** |
| **P6.2 Live Groq Adjudication** | `40` queries (`37` direct + `3` consensus), `105` evaluated claims (`effective_model=qwen/qwen3.8-27b`, `temp=0.1`, `max_tokens=1000`, `timeout=15.0s` vs planned `30.0s`) | **Correctness:** `22/22` (`100.0%`) · **Completeness:** `28/30` (`93.33%`) · **Groundedness:** `103/105` (`98.10%`) · **Faithfulness:** `105/105` (`100.0%`) · **Unsupported / Hallucination:** `0/105` (`0.0%`) · **Citation Prec.:** `98/98` (`100.0%`) · **Citation Rec.:** `92/105` (`87.62%`) · **Entailment:** `92/98` (`93.88%`) · **Abstention:** `18/18` (`100.0%`) | **Run** *(no matched non-RAES baseline)* |
| **Phase 6.5 Optimization** *(unverified)* | DuckDB RAES & FlashRank Cache *(baseline/workload/repetitions missing)* | **DuckDB RAES:** `4.19x` speedup (`101.89 ms` p50) · **FlashRank Cache:** `3.97x` speedup (`103.94 ms` p50) | **Notes-only** |

### Table 3.1b — `P5.2 EXP_01_RETRIEVAL`: Paired Top-20 Hybrid RRF vs. Deterministic RAES (No FlashRank)

Evaluated on full `SciFact` (`300` queries, `5,183` docs) and `NFCorpus` (`323` queries, `3,633` docs) with `2,000` bootstrap resamples (seed `42`), Wilcoxon paired tests, and Holm–Bonferroni correction (`normal` mode, `J10`/`C09` off). Without FlashRank reranking, deterministic RAES incurs statistically significant retrieval utility loss:

| Dataset | Metric | Cond A (Hybrid RRF) | Cond B (Det. RAES) | Mean Delta (`[CI95]`) | $p_{\text{raw}}$ / $p_{\text{Holm}}$ |
|---|---|---|---|---|---|
| **SciFact** (`300`) | `Recall@10` | `0.851056` | `0.822889` | `-0.028167` (`[-0.046171, -0.012333]`) | `0.002470` / `0.007409` |
| **SciFact** (`300`) | `Recall@20` | `0.906889` | `0.837889` | `-0.069000` (`[-0.098167, -0.042500]`) | `4.65e-6` / — |
| **SciFact** (`300`) | `nDCG@10` | `0.730940` | `0.707410` | `-0.023530` (`[-0.038554, -0.010081]`) | `0.003522` / `0.003522` |
| **SciFact** (`300`) | `MRR` | `0.701098` | `0.678795` | `-0.022303` (`[-0.038677, -0.007619]`) | `0.003291` / `0.006582` |
| **NFCorpus** (`323`) | `Recall@10` | `0.166643` | `0.158856` | `-0.007788` (`[-0.015737, -0.001902]`) | `0.000358` / `0.000715` |
| **NFCorpus** (`323`) | `Recall@20` | `0.210976` | `0.160134` | `-0.050842` (`[-0.063465, -0.039598]`) | `< 1e-16` *(stored `0.0`)* / — |
| **NFCorpus** (`323`) | `nDCG@10` | `0.355614` | `0.340904` | `-0.014710` (`[-0.023591, -0.006900]`) | `8.83e-5` / `0.000265` |
| **NFCorpus** (`323`) | `MRR` | `0.563682` | `0.563267` | `-0.000415` (`[-0.016449, 0.015684]`) | `0.354232` / `0.354232` |

## 2. Persistence Microbenchmarks (`Phase A`) & End-to-End CPU Latency (`P5.2`)

`Phase A` measures persistence overhead in isolation (`4096`-entry LRU caches + `record_query_audit_batch()`), whereas `P5.2 EXP_05_PERFORMANCE` measures full end-to-end query latency on 8-CPU WSL2 (`n=30` queries per condition; `300` isolation queries). These two timing scopes must not be compared directly.

### Table 3.2 — Persistence Microbenchmark (`Phase A`) vs. End-to-End CPU Latency (`P5.2`)

| Experiment & Mode | Scope | Measured Latency / Throughput | Status |
|---|---|---|---|
| **Phase A:** `RaesBenchmarkRunner(:memory:)` | Persistence microbenchmark (`2/2` scenarios) | `39.14 ms` mean | **Summary** |
| **Phase A:** Temp DuckDB — Cold (`1st` query) | Persistence microbenchmark | `67.16 ms` | **Summary** |
| **Phase A:** Temp DuckDB — Warm Sync (`15` runs) | Persistence microbenchmark | `50.55 ms` p50 (`62.22 ms` mean) | **Summary** |
| **Phase A:** Temp DuckDB — Warm Async (`15` runs) | Persistence microbenchmark (`async_audit=True`) | `43.90 ms` p50 (`40.40 ms` mean) | **Summary** |
| **P5.2 `EXP_05`:** Cond A Baseline (`n=30`) | End-to-end CPU (`8` vCPU WSL2) | `3498.26 ms` p50 · `3744.01 ms` p95 · `3442.50 ms` mean · `0.290 q/s` | **Run** |
| **P5.2 `EXP_05`:** Cond B Det. RAES (`n=30`) | End-to-end CPU (`8` vCPU WSL2, `1635.93 MB` RSS) | `4645.67 ms` p50 (`+32.8%` overhead) · `4972.66 ms` p95 · `4588.51 ms` mean · `0.218 q/s` | **Run** |
| **P5.2 `EXP_05`:** Isolation (`300` queries) | RAES-only vs formatter | RAES `1090.07 ms` p50 (`1528.36 ms` p95) vs formatter `0.396 ms` p50 | **Run** |

## 3. Multi-Hop Retrieval Workloads (`Phase B` vs. `Stage 2`)

Multi-hop retrieval is a **supporting retrieval enhancement**, not an isolated `RAES` screening effect. `Phase B` (`200` evaluated queries, `609` articles) and `Stage 2` (`30`-query diagnostic) are distinct workloads and are reported separately. In `Phase B`, `multihop_bench.py` skips the `50` `null_query` cases before computing `Joint` and `Partial` recall, making `150` answerable queries the inferred denominator (normal CI half-widths archived in `ablation_summary.json`).

```mermaid
flowchart LR
    Q[Multi-Hop Query] --> D[decompose_multihop_clauses]
    D --> H1[Hop-1 Per-Clause Retrieval<br/>per_hop_k = 10]
    H1 --> EXT[Extract Bridge Terms max=4<br/>+ Temporal Anchors max=3 if temporal]
    EXT -->|Combined Anchors <= 5| H2[Hop-2 Bridge Query<br/>query + anchors]
    H1 --> RRF[fuse_multihop_candidates<br/>RRF k=60, max_per_doc=2, top_k=15]
    H2 --> RRF
```
*Diagram 3.1: Two-stage multi-hop decomposition, bridge/temporal anchor extraction, and bounded-per-document RRF fusion.*

### Optional Algorithm 4 — Multi-Hop Clause & Temporal-Bridge Retrieval

**Symbols:** $q$ = multi-hop query; $\mathcal{S}(\cdot, k)$ = hybrid search function; $k_{\text{hop}}, k_{\text{final}}$ = per-hop (`10`) and final (`15`) cutoffs; $Q_{\text{sub}}$ = decomposed sub-queries; $L_1, L_{\text{all}}$ = Hop-1 and combined candidate lists; $P_{\text{top}}$ = top $4$ passages per Hop-1 list; $B, T, A_{\text{comb}}$ = bridge terms, temporal anchors, and combined anchors (`<= 5`); $q_{\text{bridge}}, C_{\text{fused}}$ = bridge query and fused output list.

> **Algorithm 4: `MultiHopBridgeSearch`$(q, \mathcal{S}, k_{\text{hop}}=10, k_{\text{final}}=15)$**
> **Require:** Query $q$, hybrid search function $\mathcal{S}(\cdot, k)$
> **Ensure:** Fused multi-hop candidate list $C_{\text{fused}}$
>
> 1. $Q_{\text{sub}} \leftarrow$ `decompose_multihop_clauses`$(q)$
> 2. **if** $Q_{\text{sub}} = \emptyset$ **then return** $[]$
> 3. $L_1 \leftarrow [\mathcal{S}(sq, k_{\text{hop}}) \text{ for } sq \in Q_{\text{sub}}]$
> 4. $P_{\text{top}} \leftarrow$ top $4$ non-empty passages per list in $L_1$
> 5. $B \leftarrow$ `extract_bridge_terms`$(q, P_{\text{top}}, \text{max}=4)$
> 6. $T \leftarrow$ `extract_temporal_anchors`$(q, P_{\text{top}}, \text{max}=3)$ **if** `is_temporal_query`$(q)$ **else** $[]$
> 7. $A_{\text{comb}} \leftarrow$ `unique_ordered`$(B \parallel T)[:5]$
> 8. $L_{\text{all}} \leftarrow L_1$
> 9. **if** $A_{\text{comb}} \neq \emptyset$ **then**
>    - $q_{\text{bridge}} \leftarrow q + \text{`` ''} +$ `join`$(A_{\text{comb}})$
>    - $L_{\text{all}} \leftarrow L_{\text{all}} \parallel [\mathcal{S}(q_{\text{bridge}}, k_{\text{hop}})]$
> 10. **return** `fuse_multihop_candidates`$(L_{\text{all}}, k=60, \text{maxPerDoc}=2, \text{topK}=k_{\text{final}})$

### Table 3.3a — `Phase B` Controlled `MultiHop-RAG` Ablation (`200` Total Queries; `150` Inferred Answerable, `609` Articles)

| Metric | Single-Shot (`multi_hop=False`) | Phase B Multi-Hop (`multi_hop=True`) | Absolute / Relative Change |
|---|---|---|---|
| **Joint Recall@10** | `58.00%` (`±7.93 pp`) | **`60.67%`** (`±7.84 pp`) | **`+2.67 pp`** (`~4.60%` rel) |
| **Joint Recall@20** | `77.33%` (`±6.72 pp`) | **`84.00%`** (`±5.89 pp`) | **`+6.67 pp`** (`~8.63%` rel) |
| **Partial Recall@10** | `82.56%` (`±3.62 pp`) | **`83.39%`** (`±3.65 pp`) | **`+0.83 pp`** |
| **Partial Recall@20** | `91.50%` (`±2.66 pp`) | **`93.78%`** (`±2.39 pp`) | **`+2.28 pp`** |
| **Inference / Comparison / Temporal (`@10`)** | `54.0%` / `74.0%` / `46.0%` | **`58.0%`** / **`76.0%`** / **`48.0%`** | `+4.0` / `+2.0` / `+2.0 pp` |
| **Null Rejection (`N=50`)** | `100.0%` | `100.0%` | `0.0 pp` |
| **Latency (mean / p50)** | `63.28 / 63.27 ms` | `101.37 / 99.64 ms` | `+38.09 / +36.37 ms` |

### Table 3.3b — `Stage 2` Multi-Hop Diagnostic (`N = 30` Queries, `609` Articles)

| Metric | Single-Shot Hybrid (`N=30`) | Multi-Hop Bridge Hybrid (`N=30`) |
|---|---|---|
| **All-Evidence Recall@15** | `63.33%` | `63.33%` |
| **Any-Evidence Recall@15** | `96.67%` | `96.67%` |
| **Mean Article Coverage@15** | `81.94%` | `81.94%` |
| **Latency (p50 / p95)** | `36.87 / 50.85 ms` | `134.68 / 208.97 ms` |

## 4. End-to-End Multi-Hop Generation Probe (`Live Groq`, `N = 20`)

Evaluated `DEFAULT_GROUNDED_SYSTEM_PROMPT` vs. `MULTIHOP_TEMPORAL_ADDENDUM` on `20` balanced `MultiHop-RAG` queries (`7` comparison, `7` temporal, `6` inference) using live Groq inference (`groq/qwen/qwen3.8-27b`, `temperature=0.0`).

### Table 3.4 — Live Groq Multi-Hop Generation Probe (`N = 20`)

| Metric | Baseline Prompt | Phase B Temporal Addendum | Absolute Change |
|---|---|---|---|
| **Overall Accuracy** | `70.00%` (`14/20`) | **`75.00%`** (`15/20`) | **`+5.00 pp`** |
| **Temporal Accuracy** | `85.71%` (`6/7`) | **`100.0%`** (`7/7`) | **`+14.29 pp`** |
| **Inference Accuracy** | `83.33%` (`5/6`) | `83.33%` (`5/6`) | `0.0 pp` |
| **Comparison Accuracy** | `42.86%` (`3/7`) | `42.86%` (`3/7`) | `0.0 pp` |
| **Non-Refusal Rate** | `95.00%` (`19/20`) | `95.00%` (`19/20`) | `0.0 pp` |
| **Ghost Citation Rate** | **`0.00%`** | **`0.00%`** | `0.0 pp` |

**Next:** [safety_gates_and_negative_results.md](./safety_gates_and_negative_results.md) analyzes `Phase C` neural safety-gate calibration (`C09` and `J10` + `J01..J10`), over-defense negative results (`NotInject`), and why both neural detectors remain disabled by default.
