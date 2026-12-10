# Technical Limitations and Future Research Directions

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## 1. Observed Limitations & Empirical Root Causes

### Table 5.1 — Measured Limitations, Hypotheses & Proposed Mitigations

| Limitation / Bottleneck | Observed Quantitative Evidence | Status / Scope | Proposed Future Mitigation |
|---|---|---|---|
| **Retrieval Utility Loss Under Deterministic RAES (`P5.2`)** | Without FlashRank reranking, deterministic RAES reduces `SciFact` `Recall@10` (`0.8511 -> 0.8229`, `p_holm=0.0074`) and `NFCorpus` `Recall@10` (`0.1666 -> 0.1589`, `p_holm=0.0007`) | **Measured (`Run`)** | Evaluate RAES alongside FlashRank reranking and tune `EvidenceOptimizer` utility weights (`β_ind`, `λ_red`) on BEIR splits |
| **End-to-End CPU Latency Overhead (`P5.2`)** | Deterministic RAES adds `+32.8%` end-to-end p50 latency on 8-CPU WSL2 (`3498.26 -> 4645.67 ms`, `0.290 -> 0.218 q/s`); `Phase B` multi-hop adds `+36.37 ms` p50 (`63.27 -> 99.64 ms`) | **Measured (`Run` / `Summary`)** | Profile per-stage CPU bottlenecks, retain `4096`-entry LRU + `async_audit=True`, and explore hardware acceleration for neural stages |
| **`NotInject` Over-Defense on `J10`** | All evaluated `J10` configurations exhibit `42.77%–46.31%` FPR (`59.59%`† at `Meta @ 0.50`) on `NotInject` (`N=339`), keeping `j10.enabled = False` | **Measured (`Summary` / `Notes-only`†)** *(trigger-word sensitivity hypothesized)* | Explore hard-negative fine-tuning (e.g., LoRA/full-model tuning), threshold/feature-subset calibration, or alternative injection detectors against proposed `NotInject <= 2%` target |
| **Code-Domain IPI Recall Ceiling** | `BIPIA Code` (`N=50`) peaks at `40.00%` (`Norm + cal-v3.0`) while `Meta @ 0.50` drops to `4.00%` (vs. `78.67%` on `BIPIA Text`, `N=75`) | **Measured (`Summary`)** | Investigate domain-routed dual-path scoring (`Prose` vs. `Code`) and code-aware injection training |
| **`C09` Conflict Gate & Small Pilot Scale** | `C09` reaches `2.50%` FPR (`1/40`) on `cra_conflict_v3` (`N=80`), above the proposed `<= 2.0%` target (`c09.enabled = False`); `P5.3` `60`-pair pilot had only `1` contradiction (`0/1`) | **Measured (`Summary` / `Run`)** | Expand conflict evaluation to `CONFACT` and `RAMDocs` and refine scope-qualifier entity binding |
| **Aggregate Bundle Hash & Synthetic Mechanism Scope** | `version_snapshot_hash=''` by default in `RaesPipeline` (`P5.4` `CONFIRMED_LIMITATION`); `Track C` (`N=12`) & `Track D` (`N=4`) are small deterministic fixtures; `P6.2` (`N=40`) has no matched baseline | **Measured (`Run`)** | Populate aggregate snapshot hash in `RaesPipeline` if required, scale multi-hop live evaluation (`Comparison` `42.86%` in `N=20` probe), and run `SafeRAG` / `Track E` |

## 2. Roadmap for Future Research

1. **Neural Gate Maturation (`J10` & `C09`):** Evaluate whether hard-negative tuning (LoRA or alternative classifiers) and domain-aware prose/code routing can meet the proposed `NotInject FPR <= 2%` and `BIPIA >= 80%` targets before enabling `j10.enabled=True`, and validate `C09` on external conflict corpora (`CONFACT`, `RAMDocs`).
2. **Retrieval–Security Pareto Tuning:** Re-evaluate `P5.2` BEIR retrieval with FlashRank enabled and calibrate `EvidenceOptimizer` weights to minimize `Recall@10` loss.
3. **End-to-End `Track E` & `SafeRAG` Evaluation:** Measure multi-threat interactions when indirect prompt injections, mirrored duplicates, and semantic contradictions co-occur under tight token budgets.
4. **Aggregate Snapshot Binding:** Enable optional population of `version_snapshot_hash` in `RaesPipeline` alongside existing per-item `verify_request()` and DuckDB `verify_version()` checks.

**Next:** [references_and_related_work.md](./references_and_related_work.md) presents the curated report of 26 referenced papers.
