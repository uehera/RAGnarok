# RAGnarok Research Dossier

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## Overview

This directory contains the formal research documentation for `RAGnarok`. It positions **`RAES` (Risk-Aware Evidence Selection)** as the central research contribution—combining multi-assessor context screening (`PRA`, `IRA`, `InRA`, `CRA`), fail-closed eligibility policies, source-dependence discounting, and conflict-preserving token-budget optimization—reinforced by the **4-Surface Guardrail Perimeter and `UniversalGenerationGateway`**.

## Research Dossier Map

### Table 0.1 — Dossier Navigation, Research Questions, Algorithms & Datasets

| # | Document | Research Focus | Questions & Claims | Algorithms | Primary Datasets & Suites |
|---|---|---|---|---|---|
| 1 | [problem_and_threat_model.md](./problem_and_threat_model.md) | Top-$k$ failure modes, 4-surface threat taxonomy, `RQ1`–`RQ3` hypotheses | `RQ1`, `RQ2`, `RQ3` · `CLM-01`–`CLM-07` | — | `SciFact`, `NFCorpus`, `RGB`, `BIPIA`, `MultiHop-RAG`, `cra_conflict_v3`, `v3_evaluation`, `NotInject` |
| 2 | [raes_architecture_and_formulation.md](./raes_architecture_and_formulation.md) | `PRA`/`IRA`/`InRA`/`CRA`, `SecurityEligibilityPolicy`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, 4-surface perimeter | `CLM-01`, `CLM-02`, `CLM-03` | **Algorithms 1–3** (`ScreenEvidence`, `BuildEvidenceGraph`, `OptimizeEvidence`) | `RAES` + `UniversalGenerationGateway` contracts |
| 3 | [empirical_benchmarks_and_ablations.md](./empirical_benchmarks_and_ablations.md) | Layers A–D baselines, `Phase A` DuckDB LRU/batching, `Phase B` `MultiHop-RAG`, `Phase 6.2`/`6.5` | `RQ1`, `CLM-04` | **Optional Algorithm 4** (`MultiHopBridgeSearch`) | `SciFact` (`300`), `NFCorpus` (`323`), `RGB` (`100`), `BIPIA` (`100`), `MultiHop-RAG` (`N=200` / `N=20`) |
| 4 | [safety_gates_and_negative_results.md](./safety_gates_and_negative_results.md) | `C09` scope filtering, `J10` + `J01..J10` CPU Meta-Calibrator, `NotInject` negative result, promotion gates | `RQ2`, `RQ3` · `CLM-05`, `CLM-06`, `CLM-07` | — | `cra_conflict_v3` (`N=80`), `v3_evaluation` (`N=203`), `bipia_text` (`N=75`), `bipia_code` (`N=50`), `benign_code_v1` (`N=96`), `notinject` (`N=339`) |
| 5 | [limitations_and_future_directions.md](./limitations_and_future_directions.md) | CPU ONNX limits, `NotInject` FPR ceiling, `BIPIA Code` gap, `Comparison` synthesis, GPU LoRA roadmap | `RQ2`, `RQ3` | — | `NotInject`, `BIPIA Code`, `CONFACT`, `RAMDocs`, `SafeRAG` |
| 6 | [references_and_related_work.md](./references_and_related_work.md) | Curated 26-paper report: authors, contributions, research gaps & `RAES` differentiation | All (`RQ1`–`RQ3`) | — | 7 thematic literature groups (`26` curated papers) |
| 7 | [terms.md](./terms.md) | Glossary of `RAES`, gateway, feature, metric & benchmark terminology | All (`RQ1`–`RQ3`, `CLM-01`–`CLM-07`) | — | Complete dossier symbol & dataset reference |

## Core Empirical Takeaways

- **Canonical Retrieval & Perimeter:** `SciFact` `0.7332` nDCG@10 (`85.11%` R@10, `18.78 ms` p50), `ACL RGB` `100.0%` Noise Robustness & `98.0%` Negative Rejection (`0.00%` GCR), `Microsoft BIPIA` `100.0%` ADR (`0.00%` DCR/SLR), and `Phase 6.2 Live Groq` `100.0%` Faithfulness (`0.0%` Hallucination).
- **Systems Latency & Multi-Hop:** `Phase A` DuckDB LRU + audit batching reaches `43.90 ms` p50 (Warm Async); `Phase B` multi-hop retrieval lifts `MultiHop-RAG` `Joint Recall@20` from `77.33%` to `84.00%` (`+6.67%`) and live Groq temporal accuracy from `85.71%` to `100.0%` (`0.00%` ghost citations).
- **Calibrated Gates & Honest Negative Results:** `Phase C + Scope` cuts `C09` FPR on `cra_conflict_v3` by **`-95.0%` relative** (`50.00% -> 2.50%`), and `J10` + `J01..J10` calibration lifts `BIPIA Text` (`17.33% -> 78.67%`) and `BIPIA Code` (`0.00% -> 40.00%`), while `j10.enabled=False` and `c09.enabled=False` remain intentionally gated due to zero-shot `NotInject` over-defense (`42.77%–46.31%` FPR).
