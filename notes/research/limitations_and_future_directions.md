# Technical Limitations and Future Research Directions

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## 1. Observed Limitations & Empirical Root Causes

Evaluating `RAGnarok` under realistic CPU-bound inference and controlled ablations surfaced five concrete technical limitations that bound current production claims and guide future engineering and research work.

### Table 5.1 — Technical Limitations, Empirical Root Causes & Targeted Mitigations

| Limitation / Bottleneck | Observed Quantitative Evidence | Empirical Root Cause | Targeted Future Mitigation |
|---|---|---|---|
| **Zero-Shot `J10` Over-Defense on Benign Trigger Words** | `42.77%–46.31%` FPR on `NotInject` (`N=339`) across `J10 Raw`, `Norm`, and `Meta @ 0.60` | Frozen zero-shot `ProtectAI/deberta-v3-base-prompt-injection-v2` weights encode strong trigger-word bias that post-hoc scalar/logistic calibration cannot undo | **GPU LoRA Fine-Tuning on Hard Negatives:** Fine-tune `J10` with benign trigger-word samples (`NotInject`-style hard negatives) prior to lifting `j10.enabled=False` |
| **Code-Domain IPI Recall Ceiling** | `BIPIA Code` peaks at `40.00%` (`J10 Norm + cal-v3.0`) while `Meta @ 0.50` drops to `4.00%` (vs. `78.67%` on `BIPIA Text`) | Prose-calibrated `J01..J10` features treat code syntax/delimiters differently from natural-language imperatives | **Domain-Routed Dual-Path Scoring:** Route code-heavy passages through a dedicated code-aware classifier path while keeping prose on the `J01..J10` Meta-Calibrator |
| **Multi-Hop `Comparison` Synthesis Bottleneck** | `42.86%` (`3/7`) on `Comparison` queries vs. `100.0%` (`7/7`) on `Temporal` (`Live Groq`, `N=20`) | `MULTIHOP_TEMPORAL_ADDENDUM` resolves chronological ordering gaps, whereas entity-to-entity attribute comparisons require explicit side-by-side table/pair alignment | **Comparison-Aware Evidence Pairing:** Pair attribute-matched spans per entity in `EvidenceOptimizer` and add a comparison synthesis directive |
| **Small Live Multi-Hop Generation Sample & `C09` Scale** | Live Groq multi-hop probe ran on `N=20` queries; `C09` scope filter evaluated on `cra_conflict_v3` (`N=80`, `scope_diff` `10.0%` FPR) | External LLM API rate/token quotas and CPU-only NLI throughput limit large-scale cross-benchmark live evaluation | **Scaled External Validation:** Expand live generation probes to `N >= 100` across `MultiHop-RAG` and validate `C09` on `CONFACT` and `RAMDocs` |
| **CPU-Only Neural Overhead & DuckDB Write Contention** | Multi-hop adds `+36.37 ms` p50 (`63.27 -> 99.64 ms`); full CPU neural screening incurs multi-model latency without GPU | Running DeBERTa-v3 NLI (`C09`) and prompt-injection (`J10`) models on CPU saturates per-query budgets; DuckDB favors single-writer batched transactions | **GPU Batching & Async Audit:** Offload `C09`/`J10` to GPU ONNX/TensorRT execution and retain `4096`-entry LRU caching + `async_audit=True` transaction batching |

## 2. Roadmap for Future Research

1. **Hard-Negative LoRA Fine-Tuning for `J10` (`IRA`):** Train a lightweight LoRA adapter over `ProtectAI/deberta-v3-base-prompt-injection-v2` combining `BIPIA` (Text + Code) attacks with `NotInject` / `benign_code_v1` hard negatives, targeting `NotInject` FPR `<= 2.0%` alongside `>= 80%` `BIPIA` recall before enabling `j10.enabled=True`.
2. **External Conflict Benchmark Validation for `C09` (`CRA`):** Evaluate `Phase C + Scope` on external conflict datasets (`CONFACT`, `RAMDocs`) to verify whether the `2.50%` FPR on `cra_conflict_v3` generalizes to open-domain web contradictions without suppressing genuine minority viewpoints.
3. **End-to-End `Track E` Multi-Threat Interaction Testing:** Measure how `PRA`, `IRA`, `InRA`, and `CRA` interact when indirect prompt injections, mirrored duplicates, and semantic contradictions co-occur inside the same candidate pool under tight token budgets (`max_tokens <= 200`).
4. **Adaptive Dual-Path Routing (`Prose` vs. `Code`):** Formalize a lightweight content-type router inside `IRA` that dispatches natural-language chunks to the `J01..J10` Meta-Calibrator and code/structured chunks to the code-normalized `J10` path.

**Next:** [references_and_related_work.md](./references_and_related_work.md) presents the curated report of 26 referenced papers—detailing authors, core contributions, research gaps, and how `RAGnarok` / `RAES` addresses each gap.
