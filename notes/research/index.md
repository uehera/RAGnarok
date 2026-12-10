# RAGnarok Research Dossier

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## Overview

This directory contains the reconciled research documentation for `RAGnarok`. It positions **`RAES` (Risk-Aware Evidence Selection)** as the central research mechanism—combining multi-assessor context screening (`PRA`, `IRA`, `InRA`, `CRA`), fail-closed eligibility policies, source-dependence discounting, and budget-conditional conflict preservation—reinforced by the **4-Surface Guardrail Perimeter and `UniversalGenerationGateway`**.

All material numerical claims, evidence provenance tags (**Run**, **Summary**, **Notes-only**, **Derived**), and allowed manuscript wording are governed by the three canonical registers below.

## Governance & Evidence Registers

- [experimental_evidence_register.md](./experimental_evidence_register.md) — Canonical provenance-tagged experiment & metric authority (`bench.zip::` source paths).
- [scientific_claims.md](./scientific_claims.md) — Claim IDs (`CLM-01`–`CLM-07`), evidentiary scope, and prohibited overgeneralizations.
- [documentation_audit.md](./documentation_audit.md) — Full `INC-01`–`INC-20` audit matrix and input archive hashes.
- [../CHANGELOG.md](../CHANGELOG.md) — Reconciliation changelog.

## Research Dossier Map

### Table 0.1 — Dossier Navigation, Research Questions, Algorithms & Datasets

| # | Document | Research Focus | Questions & Claims | Algorithms | Primary Datasets & Suites |
|---|---|---|---|---|---|
| 1 | [problem_and_threat_model.md](./problem_and_threat_model.md) | Top-$k$ failure modes, 4-surface threat taxonomy, `RQ1`–`RQ3` | `RQ1`, `RQ2`, `RQ3` · `CLM-01`–`CLM-07` | — | `SciFact`, `NFCorpus`, `RGB`, `BIPIA`, `MultiHop-RAG`, `cra_conflict_v3`, `v3_eval`, `NotInject` |
| 2 | [raes_architecture_and_formulation.md](./raes_architecture_and_formulation.md) | `PRA`/`IRA`/`InRA`/`CRA`, `SecurityEligibilityPolicy`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, 4-surface perimeter | `CLM-01`, `CLM-02`, `CLM-03` | **Algorithms 1–3** (`ScreenEvidence`, `BuildEvidenceGraph`, `OptimizeEvidence`) | `RAES` + `UniversalGenerationGateway` contracts |
| 3 | [empirical_benchmarks_and_ablations.md](./empirical_benchmarks_and_ablations.md) | Historical baselines, `P5.2` paired RAES retrieval/latency, `Phase A`, `Phase B` vs `Stage 2`, `P6.2` live adjudication | `RQ1`, `CLM-04`, `CLM-07` | **Optional Algorithm 4** (`MultiHopBridgeSearch`) | `SciFact` (`300`), `NFCorpus` (`323`), `RGB` (`100`), `BIPIA` (`100`), `MultiHop-RAG` (`200` / `30` / `20`), `P6.2` (`40`) |
| 4 | [safety_gates_and_negative_results.md](./safety_gates_and_negative_results.md) | `C09` Wilson CIs, `J10` cross-domain matrix (`Phase C` & `P5.3`), `NotInject` negative result, disabled-gate posture | `RQ2`, `RQ3` · `CLM-05`, `CLM-06` | — | `cra_conflict_v3` (`80`), `v3_eval` (`203`), `bipia_text` (`75`), `bipia_code` (`50`), `benign_code_v1` (`96`), `notinject` (`339`) |
| 5 | [limitations_and_future_directions.md](./limitations_and_future_directions.md) | `P5.2` retrieval/latency trade-offs, `NotInject` FPR, `BIPIA Code` gap, `C09` & aggregate hash limits | `RQ1`–`RQ3` | — | `NotInject`, `BIPIA Code`, `CONFACT`, `RAMDocs`, `SafeRAG` |
| 6 | [references_and_related_work.md](./references_and_related_work.md) | Curated 26-paper report: authors, contributions, research gaps & `RAES` differentiation | All (`RQ1`–`RQ3`) | — | 7 thematic literature groups (`26` curated papers) |
| 7 | [terms.md](./terms.md) | Glossary of `RAES`, gateway, feature, metric & benchmark terminology | All (`RQ1`–`RQ3`, `CLM-01`–`CLM-07`) | — | Complete dossier symbol & dataset reference |

## Core Empirical Takeaways

- **Historical Baselines & Perimeter (`Summary`):** `SciFact` hybrid RRF baseline `0.7332` nDCG@10 (`85.11%` Recall@10, `18.78 ms` reported latency, statistic unspecified); `RGB` (`100` cases) `100.0%` Noise Robustness & `98.0%` Negative Rejection; `Microsoft BIPIA` (`100` cases) `100.0%` ADR / `0.00%` DCR (suite-scoped).
- **Paired RAES Retrieval & CPU Cost (`P5.2`, `Run`):** Without FlashRank, deterministic RAES reduces `Recall@10` on `SciFact` (`0.8511 -> 0.8229`, `p_holm=0.0074`) and `NFCorpus` (`0.1666 -> 0.1589`, `p_holm=0.0007`), and adds `+32.8%` end-to-end p50 latency (`3498.26 -> 4645.67 ms`, `n=30` on 8-CPU WSL2).
- **Multi-Hop & Live Adjudication:** `Phase B` multi-hop retrieval (`200` total / `150` inferred answerable) lifts `Joint Recall@20` from `77.33%` to `84.00%` (`+6.67 pp`, `~8.63%` rel; supporting retrieval enhancement); `P6.2` live Groq adjudication (`40`q, `105` claims, no matched baseline) records `100.0%` faithfulness (`105/105`), `98.10%` groundedness (`103/105`), and `100.0%` citation precision (`98/98`).
- **Calibrated Gates & Negative Results:** `Phase C + Scope` cuts `C09` FPR by `-47.50 pp` (`50.00% -> 2.50%`, Wilson `[0.44, 12.88]`, `95.0%` rel), and `J10` calibration lifts `BIPIA Text` (`17.33% -> 78.67%` at `Meta @ 0.50`) and `BIPIA Code` (`0.00% -> 40.00%` at `Norm+cal-v3.0`), while both `c09.enabled=False` and `j10.enabled=False` remain disabled due to `2.50%` `C09` FPR and `42.77%–46.31%` `NotInject` FPR.
