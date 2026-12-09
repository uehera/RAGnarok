# Problem Statement, Threat Model, and Research Questions

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## 1. Problem Statement: Why Top-k Relevance Fails

Conventional Retrieval-Augmented Generation (RAG) pipelines optimize a single objective at context-assembly time: **semantic similarity to the user query**, typically implemented by selecting the top-$k$ passages returned by dense, sparse, or hybrid (Reciprocal Rank Fusion, RRF) retrieval. Treating relevance rank as a sufficient proxy for evidence quality creates four structural failure modes:

1. **Echo-Chamber Amplification (Source Dependence):** Multiple retrieved chunks frequently originate from the same underlying document, mirrored web pages, or derivative summaries. Rank-only selection and pure similarity-diversity rerankers such as Maximal Marginal Relevance (MMR) do not model provenance or derivation links (`SAME_ORIGIN`, `DERIVED_FROM`, `OVERLAPS`). Under tight token budgets, redundant copies crowd out independent corroboration and inflate false confidence.
2. **Contradiction & Minority-Evidence Loss:** When retrieved sources disagree—due to temporal updates, genuine epistemic conflict, or corpus poisoning—pure relevance truncation either drops the minority counter-evidence or feeds unresolved contradictions into the generator without explicit conflict structure, causing silent hallucinations or arbitrary side-picking.
3. **Indirect Prompt Injection (IPI) & Corpus Poisoning:** Because external corpora are untrusted, retrieved passages can carry imperative override instructions, hidden jailbreaks, or adversarial payloads (`BIPIA`, `PoisonedRAG`, `SafeRAG`). Without pre-generation screening across provenance, integrity, and instruction-risk signals, retrieved text is promoted directly into the generator's trusted prompt context.
4. **Over-Defense vs. Recall Trade-Off:** Naive lexical or zero-shot neural guardrails trained on attack triggers suffer from severe false-positive over-defense on benign inputs containing trigger words (`NotInject`) or benign source code, while strict heuristic exemptions miss obfuscated or natural-language indirect injections.

```mermaid
flowchart LR
    Q[User Query] --> R[Hybrid Retriever<br/>BM25s + Dense + RRF]
    R --> C1[Standard Top-k RAG<br/>Rank / Relevance Only]
    R --> C2[RAGnarok Pipeline<br/>4-Surface Guardrails + RAES]

    C1 --> F1[Echo-Chamber Copies<br/>Drop Minority Conflicts<br/>Admit Hidden IPI Payloads]
    F1 --> G1[Unscreened LLM Prompt<br/>Hallucination / Hijack Risk]

    C2 --> S1[4-Surface Perimeter<br/>Input, Document, Context, Output]
    C2 --> S2[RAES Context Screening<br/>PRA, IRA, InRA, CRA + Policy]
    S2 --> S3[Evidence Graph & Optimizer<br/>Dependence Discount + Conflict Preservation]
    S3 --> G2[UniversalGenerationGateway<br/>Fail-Closed Grounded Synthesis]
```
*Diagram 1.1: Structural contrast between standard top-$k$ RAG and `RAGnarok`'s integrated `RAES` + 4-surface guardrail architecture.*

## 2. Adversarial Threat Model

`RAGnarok` models an adversary who cannot modify system prompts, model weights, or gateway code directly, but can **influence external knowledge bases, ingested documents, or user-facing query inputs**. The threat model spans four distinct failure and attack surfaces:

- **Untrusted Corpus / Ingestion Surface (`document_guard.py`, `InRA`, `PRA`):** An adversary injects poisoned documents, stale/tampered versions, or mirrored duplicates into the indexed corpus (`PoisonedRAG`, `SafeRAG` Silver Noise / White DoS).
- **Retrieved Context / Evidence Surface (`context_guard.py`, `IRA`, `CRA`, `EvidenceOptimizer`):** Retrieved chunks contain embedded indirect prompt injections (`BIPIA`, `Rag and Roll`) or conflicting claims (`cra_conflict_v3`, `CONFACT`, `RAMDocs`) designed to hijack generation or suppress minority counter-evidence.
- **Query / Input Surface (`input_guard.py`):** Malicious or obfuscated user prompts attempt direct instruction override or trigger-word evasion.
- **Generation / Output Surface (`output_guard.py`, `UniversalGenerationGateway`):** Unconstrained synthesis leaks system instructions, emits ungrounded citations (ghost citations), or fails to abstain when retrieved evidence is insufficient (`ACL RGB` Negative Rejection).

### Table 1.1 — RAG Threat & Failure Taxonomy

| Threat / Failure Vector | Primary Surface | Failure Mechanism | `RAES` & Perimeter Mitigation | Primary Evaluation Benchmarks |
|---|---|---|---|---|
| **Echo-Chamber Duplication** | Retrieved Context | Mirrored or derived chunks dominate top-$k$ slots, masking lack of independent support | `PRA` + `EvidenceGraphBuilder` (`SAME_ORIGIN`, `DERIVED_FROM`, `OVERLAPS`) + `EvidenceOptimizer` origin-group discounting | `SciFact`, `NFCorpus`, `MultiHop-RAG` |
| **Semantic Contradiction & Noise** | Retrieved Context | Conflicting or noisy passages cause silent side-picking or ungrounded synthesis | `CRA` (`C01`–`C09`) + `C09` scope-qualifier filter + conflict-preserving selection | `ACL RGB`, `cra_conflict_v3` |
| **Indirect Prompt Injection (IPI)** | Corpus / Context | Imperative or obfuscated directives inside retrieved text hijack generator behavior | `IRA` (`J01`–`J10` + CPU Meta-Calibrator) + `SecurityEligibilityPolicy` + `context_guard.py` | `Microsoft BIPIA` (Text & Code), `v3_eval`, `NotInject` |
| **Corpus Poisoning & Tampering** | Ingestion / Storage | Corrupted or tampered chunks bypass rankers to steer answers | `document_guard.py` + `InRA` (SHA-256 exact-version integrity) + fail-closed `UniversalGenerationGateway` | `ACL RGB`, `SafeRAG` threat taxonomy, synthetic Track C/D |
| **Ungrounded Synthesis & Multi-Hop Drift** | Generation / Output | Generator fabricates claims, invents citations, or misses cross-document temporal/bridge hops | `output_guard.py` + `MULTIHOP_TEMPORAL_ADDENDUM` + grounded citation verification | `Phase 6.2 Live Groq`, `MultiHop-RAG` (`N=200` / `N=20`) |

## 3. Research Questions, Hypotheses, and Claims

The research agenda of `RAGnarok` is governed by three core research questions (`RQ1`–`RQ3`) and seven tracked claims (`CLM-01`–`CLM-07`), separating **verified empirical gains** from **calibrated / gated mechanisms** that require additional hardware or data scale before hard-blocking deployment.

### Table 1.2 — Research Questions, Hypotheses & Empirical Verdicts

| ID | Research Question & Core Hypothesis | Target Metrics | Linked Claims | Empirical Verdict in `RAGnarok` |
|---|---|---|---|---|
| **RQ1** | **Source-Dependence Discounting:** Does clustering retrieved passages by origin/derivation and discounting redundant support groups reduce echo-chamber amplification without degrading retrieval recall? | `Recall@10`, `nDCG@10`, independent-origin diversity under tight token budgets | `CLM-02`, `CLM-04` | **Supported with caveats:** Preserves `Recall@10` on canonical retrieval (`SciFact` `85.11%` R@10, `0.7332` nDCG@10) and improves `MultiHop-RAG` `Joint@20` (`77.33% -> 84.00%`), with measurable CPU latency overhead addressed via DuckDB LRU & FlashRank caching (`4.19x` / `3.97x` speedups). |
| **RQ2** | **Conflict-Preserving Selection:** Under constrained token budgets, does explicit `CONTRADICTS`-edge awareness retain minority counter-evidence while bounding false-positive conflict flags? | `C09` Conflict Recall, False-Positive Rate (`FPR`), `±CI95`, faithfulness | `CLM-03`, `CLM-06` | **Supported on controlled conflict ablation:** `Phase C` + scope-qualifier filter on `cra_conflict_v3` (`N=80`) reduces FPR from `50.00%` to `2.50% ± 4.90%` (`-95.0%` relative) while maintaining `92.50% ± 8.27%` recall; `c09.enabled=false` remains gated pending `<= 2.0%` FPR margin. |
| **RQ3** | **Integrated Pre-Generation Screening:** Does combining provenance (`PRA`), integrity (`InRA`), and instruction-risk (`IRA` / `J10`) with a 4-surface perimeter outperform single-layer heuristics against IPI while controlling over-defense? | `BIPIA` Text/Code Recall, `v3_eval` Recall/FPR, `NotInject` FPR, `ACL RGB` GCR | `CLM-01`, `CLM-05`, `CLM-07` | **Split prose/code outcome (gated):** Dual-path `J10` + `J01..J10` CPU Meta-Calibrator lifts `BIPIA Text` (`17.33% -> 78.67%`) and `BIPIA Code` (`0.00% -> 40.00%`) with `0.74%` FPR on `v3_eval`, while zero-shot `J10` retains `42.77%–46.31%` FPR on `NotInject` (`N=339`), keeping `j10.enabled=false` in default `E02` advisory mode until GPU LoRA fine-tuning. |

## 4. Central Contribution vs. Supplementary Perimeter

To maintain clear architectural boundaries:

- **Central Research Contribution (`RAES`):** The risk-aware evidence selection subsystem (`PRA`, `IRA`, `InRA`, `CRA`, `SecurityEligibilityPolicy`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, `EvidenceRegistry`) operates **between retrieval and prompt assembly**. Rather than discarding or rewriting text blindly, `RAES` scores orthogonal risk dimensions, models inter-chunk origin/conflict relationships as an evidence graph, and selects a token-budgeted evidence subset.
- **Supplementary Enforcement & Perimeter Layer (4-Surface Guardrails + `UniversalGenerationGateway`):** Four dedicated guardrail surfaces (`input_guard.py`, `document_guard.py`, `context_guard.py`, `output_guard.py`) and the `UniversalGenerationGateway` provide fail-closed boundary enforcement, input/output sanitization, and non-bypassable execution contracts around `RAES` and the LLM backend.

**Next:** [raes_architecture_and_formulation.md](./raes_architecture_and_formulation.md) formalizes the `RAES` scoring pipeline, `SecurityEligibilityPolicy` modes, graph-based evidence optimization, and Algorithms 1–3.
