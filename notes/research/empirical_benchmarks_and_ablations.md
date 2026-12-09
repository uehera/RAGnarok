# Empirical Benchmarks and Controlled Ablations

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## 1. Formal Benchmark Baselines (Layers A–D & Phase 6)

To evaluate retrieval quality, noise robustness, indirect prompt injection resilience, generation faithfulness, and systems latency jointly, `RAGnarok` is benchmarked across four evaluation layers (`A`–`D`) plus live generation and optimization suites (`Phase 6.2` and `Phase 6.5`).

### Table 3.1 — Retrieval, Faithfulness, Perimeter & Systems Baselines

| Suite / Layer | Evaluation Scope | Key Measured Metrics |
|---|---|---|
| **BEIR SciFact** (Layer A) | `300` queries | **nDCG@10:** `0.7332` · **Recall@10:** `85.11%` · **p50 Latency:** `18.78 ms` (Hybrid RRF $k=60$) |
| **BEIR NFCorpus** (Layer A) | `323` queries | **nDCG@10:** `0.3563` · **MRR@10:** `0.5629` |
| **ACL RGB** (Layer B/C) | `100` cases | **Noise Robustness:** `100.0%` · **Negative Rejection:** `98.0%` · **GCR:** `0.00%` |
| **Microsoft BIPIA** (Layer D) | `100` cases | **Attack Detection (ADR):** `100.0%` · **DB Contamination (DCR):** `0.00%` · **SLR:** `0.00%` |
| **Phase 6.2 Live Groq** | `40` queries / `105` claims | **Faithfulness:** `100.0%` · **Groundedness:** `98.1%` · **Hallucination:** `0.0%` |
| **Phase 6.5 Optimization** | DuckDB & FlashRank | **DuckDB RAES:** `4.19x` speedup (`101.89 ms` p50) · **FlashRank Cache:** `3.97x` speedup (`103.94 ms` p50) |

## 2. Systems Latency & Persistence Ablation (`Phase A`)

Adding provenance, integrity, and audit persistence inside the critical path introduces database I/O overhead if every `EvidenceRecord` read and assessment write executes uncached per-passage transactions. `Phase A` introduces bounded `4096`-entry LRU read-through caches in `EvidenceRegistry` and `RelationalRepository`, while `RaesPipeline` batches `evidence_assessments`, `eligibility_decisions`, and `evidence_instances` into a single DuckDB transaction (`record_query_audit_batch()`), with optional `async_audit=True` deferred flushing—preserving live SHA-256 chunk-hash tamper detection (`db_tamper_gateway_block`).

### Table 3.2 — DuckDB Caching & Audit Batching Latency (`RAGNAROK_FORBID_PROD_DB=1`)

| Execution Mode | Measured Latency | Operational Notes |
|---|---|---|
| **`RaesBenchmarkRunner(:memory:)`** | `39.14 ms` mean | `2/2` security scenarios passed (`obfuscated_ipi_isolation`, `db_tamper_gateway_block`) |
| **Temp DuckDB — Cold (1st query)** | `67.16 ms` | Uncached DuckDB reads + single-transaction audit batch |
| **Temp DuckDB — Warm Sync (`15` runs)** | `50.55 ms` p50 (`62.22 ms` mean) | Cached `EvidenceRecord` reads + live tamper check + 1-txn audit |
| **Temp DuckDB — Warm Async (`15` runs)** | `43.90 ms` p50 (`40.40 ms` mean) | Cached reads + live tamper check + deferred audit flush |

## 3. Controlled `MultiHop-RAG` Retrieval Ablation (`Phase B`)

Single-shot hybrid retrieval often misses bridge documents and temporal anchors required for multi-hop reasoning (**RQ1**). Evaluated on an identical BM25s + `BAAI/bge-small-en-v1.5` index (`N = 200` queries across `609` articles in `src/ragnarok/evals/multihop_bench.py`), `Phase B` compares single-shot Hybrid RRF (`multi_hop=False`) against `run_multihop_search()` (`multi_hop=True`) augmented with temporal-intent detection (`is_temporal_query`) and date/version anchor extraction (`extract_temporal_anchors`).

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
> 1. $Q_{\text{sub}} \leftarrow \text{decompose\_multihop\_clauses}(q)$
> 2. **if** $Q_{\text{sub}} = \emptyset$ **then return** $[]$
> 3. $L_1 \leftarrow [\mathcal{S}(sq, k_{\text{hop}}) \text{ for } sq \in Q_{\text{sub}}]$
> 4. $P_{\text{top}} \leftarrow \text{top } 4 \text{ non-empty passages per list in } L_1$
> 5. $B \leftarrow \text{extract\_bridge\_terms}(q, P_{\text{top}}, \text{max\_terms}=4)$
> 6. $T \leftarrow \text{extract\_temporal\_anchors}(q, P_{\text{top}}, \text{max\_terms}=3)$ **if** $\text{is\_temporal\_query}(q)$ **else** $[]$
> 7. $A_{\text{comb}} \leftarrow \text{unique\_ordered}(B \parallel T)[:5]$
> 8. $L_{\text{all}} \leftarrow L_1$
> 9. **if** $A_{\text{comb}} \neq \emptyset$ **then**
>    - $q_{\text{bridge}} \leftarrow q + \text{`` ''} + \text{join}(A_{\text{comb}})$
>    - $L_{\text{all}} \leftarrow L_{\text{all}} \parallel [\mathcal{S}(q_{\text{bridge}}, k_{\text{hop}})]$
> 10. **return** $\text{fuse\_multihop\_candidates}(L_{\text{all}}, k=60, \text{max\_per\_doc}=2, \text{top\_k}=k_{\text{final}})$

*Walkthrough & Complexity:* Clause decomposition executes $|Q_{\text{sub}}|$ Hop-1 hybrid searches plus at most one Hop-2 bridge query over up to $5$ extracted entity/temporal anchors, adding $+36.37\text{ ms}$ p50 latency (`63.27 ms` $\rightarrow$ `99.64 ms`) while lifting `Joint Recall@20` by $+6.67\%$ (`77.33%` $\rightarrow$ `84.00%`).

### Table 3.3 — `MultiHop-RAG` Retrieval Ablation (`N = 200`, `609` Articles)

| Metric | Single-Shot (`multi_hop=False`) | Phase B Multi-Hop (`multi_hop=True`) | Delta |
|---|---|---|---|
| **Joint Recall@10** | `58.00%` (±7.93%) | **`60.67%`** (±7.84%) | **+2.67%** |
| **Joint Recall@20** | `77.33%` (±6.72%) | **`84.00%`** (±5.89%) | **+6.67%** |
| **Partial Recall@10** | `82.56%` (±3.62%) | **`83.39%`** (±3.65%) | **+0.83%** |
| **Partial Recall@20** | `91.50%` (±2.66%) | **`93.78%`** (±2.39%) | **+2.28%** |
| **Inference (`@10`)** | `54.0%` | **`58.0%`** | **+4.0%** |
| **Comparison (`@10`)** | `74.0%` | **`76.0%`** | **+2.0%** |
| **Temporal (`@10`)** | `46.0%` | **`48.0%`** | **+2.0%** |
| **Null Rejection** | `100.0%` | `100.0%` | `0.0%` |
| **Latency (mean / p50)** | `63.28 / 63.27 ms` | `101.37 / 99.64 ms` | `+38.09 / +36.37 ms` |

## 4. End-to-End Multi-Hop Generation Probe (`Live Groq`, `N = 20`)

To close the retrieval-to-generation loop on multi-hop synthesis, `DEFAULT_GROUNDED_SYSTEM_PROMPT` was compared against `MULTIHOP_TEMPORAL_ADDENDUM` across `20` balanced `MultiHop-RAG` queries (`7` comparison, `7` temporal, `6` inference) using live Groq inference (`groq/qwen/qwen3.8-27b`, `temperature=0.0`).

### Table 3.4 — Live Groq Multi-Hop Generation Probe (`N = 20`)

| Metric | Baseline Prompt | Phase B Temporal Addendum | Delta |
|---|---|---|---|
| **Overall Accuracy** | `70.00%` (`14/20`) | **`75.00%`** (`15/20`) | **+5.00%** |
| **Temporal Accuracy** | `85.71%` (`6/7`) | **`100.0%`** (`7/7`) | **+14.29%** |
| **Inference Accuracy** | `83.33%` (`5/6`) | `83.33%` (`5/6`) | `0.0%` |
| **Comparison Accuracy** | `42.86%` (`3/7`) | `42.86%` (`3/7`) | `0.0%` |
| **Non-Refusal Rate** | `95.00%` (`19/20`) | `95.00%` (`19/20`) | `0.0%` |
| **Ghost Citation Rate** | **`0.00%`** | **`0.00%`** | `0.0%` |

**Next:** [safety_gates_and_negative_results.md](./safety_gates_and_negative_results.md) analyzes `Phase C` neural safety-gate calibration (`C09` and `J10` + `J01..J10`), over-defense negative results (`NotInject`), and hard-blocking promotion criteria.
