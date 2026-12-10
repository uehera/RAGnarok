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
| **Semantic Contradiction & Noise** | Retrieved Context | Conflicting or noisy passages cause silent side-picking or ungrounded synthesis | `CRA` (`C01`–`C09`) + `C09` scope-qualifier filter (gated) + budget-conditional conflict preservation | `RGB`, `cra_conflict_v3` |
| **Indirect Prompt Injection (IPI)** | Corpus / Context | Imperative or obfuscated directives inside retrieved text hijack generator behavior | `IRA` (`J01`–`J09` active; `J10` gated) + `SecurityEligibilityPolicy` + `context_guard.py` | `BIPIA` (perimeter `100` cases; Phase C `75`/`50`), `v3_eval`, `NotInject` |
| **Corpus Poisoning & Tampering** | Ingestion / Storage | Corrupted or tampered chunks bypass rankers to steer answers | `document_guard.py` + `InRA` (SHA-256 content-version integrity) + per-item `UniversalGenerationGateway` verification | `RGB`, `SafeRAG` taxonomy (not executed), synthetic Track C/D |
| **Ungrounded Synthesis & Multi-Hop Drift** | Generation / Output | Generator fabricates claims, invents citations, or misses cross-document temporal/bridge hops | `output_guard.py` + `MULTIHOP_TEMPORAL_ADDENDUM` + grounded citation verification | `Phase 6.2 Live Groq` (`N=40`), `MultiHop-RAG` (`N=200` / `N=20` probe) |

## 3. Research Questions, Hypotheses, and Claims

The research agenda of `RAGnarok` is governed by three core research questions (`RQ1`–`RQ3`) and seven tracked claims (`CLM-01`–`CLM-07`), separating **verified empirical gains** from **calibrated / gated mechanisms** that require additional hardware or data scale before hard-blocking deployment.

### Table 1.2 — Research Questions, Hypotheses & Empirical Verdicts

| ID | Research Question & Core Hypothesis | Target Metrics | Linked Claims | Empirical Verdict in `RAGnarok` |
|---|---|---|---|---|
| **RQ1** | **Source-Dependence & Retrieval Utility:** How does origin-group clustering and source-dependence discounting affect independent-origin coverage and retrieval utility (`Recall@10`, `nDCG@10`), and what latency/utility trade-offs arise? | `Recall@10`, `nDCG@10`, `MRR`, reference origin-group representation | `CLM-02`, `CLM-04` | **Mixed / Trade-off:** In `EXP-06.1 Track D` (`N=2` source-dependence fixtures at `100` tokens), integrated RAES increases represented origin groups (`1/2 -> 2/2`); in `P5.2` (`300` SciFact / `323` NFCorpus without FlashRank), deterministic RAES reduces `Recall@10` (`p_holm < 0.01`) and adds `+32.8%` p50 latency. Separately, Phase B multi-hop retrieval improves `Joint Recall@20` (`77.33% -> 84.00%`, `+6.67 pp`). |
| **RQ2** | **Conflict-Preserving Selection:** Under what token budgets does `preserve_conflicts` improve recorded conflict-pair preservation, and how well does `C09` filtering bound false-positive conflict flags? | Recorded conflict preservation, `C09` Recall, `FPR`, Wilson `95%` CI | `CLM-03`, `CLM-06` | **Conditional / Gated:** `EXP-06.1` Track C/D runners record `1/1` (`100%`) conflict preservation vs `0/1` (`0%`) under `Condition C`, whereas tight `100`-token fixtures preserve `0/1` in both. On `cra_conflict_v3` (`N=80`), `Phase C + Scope` lowers `C09` FPR by `-47.50 pp` (`50.00% -> 2.50%`, `95.0%` rel) at `92.50%` recall, but `c09.enabled=False` remains disabled. |
| **RQ3** | **Integrated Pre-Generation Screening:** How does combining provenance (`PRA`), content-version integrity (`InRA`), and instruction-risk (`IRA`) screening with a 4-surface perimeter perform on evaluated security tests, and what over-defense/latency limits remain? | `BIPIA` perimeter ADR, `BIPIA` Text/Code recall, `v3_eval` Recall/FPR, `NotInject` FPR, `Track C` | `CLM-01`, `CLM-05`, `CLM-07` | **Suite-Scoped & Gated:** `Track C` (`N=12` synthetic) blocks `3/3` malicious vs `0/3` in `E01`; `BIPIA` perimeter (`100` cases) achieves `100.0%` ADR / `0.00%` DCR (`0/50` payload-only deterministic recall in `P5.3`). Phase C `J10` calibration lifts `BIPIA Text` (`17.33% -> 78.67%` at `Meta @ 0.50`) and `BIPIA Code` (`0.00% -> 40.00%` at `Norm+cal-v3.0`), but `NotInject` FPR (`42.77%–46.31%`) keeps `j10.enabled=False`. |

## 4. Central Contribution vs. Supplementary Perimeter

To maintain clear architectural boundaries:

- **Central Research Contribution (`RAES`):** The risk-aware evidence selection subsystem (`PRA`, `IRA`, `InRA`, `CRA`, `SecurityEligibilityPolicy`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, `EvidenceRegistry`) operates **between retrieval and prompt assembly**, scoring four distinct risk dimensions and selecting a token-budgeted evidence subset.
- **Supplementary Enforcement & Perimeter Layer (4-Surface Guardrails + `UniversalGenerationGateway`):** Four dedicated guardrail surfaces (`input_guard.py`, `document_guard.py`, `context_guard.py`, `output_guard.py`) and the `UniversalGenerationGateway` provide per-item eligibility/version verification, in-memory `context_payload` snapshot isolation, and input/output sanitization around `RAES` and the LLM backend.

**Next:** [raes_architecture_and_formulation.md](./raes_architecture_and_formulation.md) formalizes the `RAES` scoring pipeline, `SecurityEligibilityPolicy` modes, graph-based evidence optimization, and Algorithms 1–3.
