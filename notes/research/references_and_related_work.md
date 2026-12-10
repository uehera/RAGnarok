# Curated References and Related Work

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## 1. Literature Coverage Overview

This reference report curates **26 foundational, security, conflict-resolution, optimization, and benchmark works** organized across seven thematic areas. Rather than listing citations passively, each entry documents the **authors**, **core contribution**, **identified research gap**, and **exact differentiation in `RAGnarok` / `RAES`**.

### Table 6.1 — Literature-to-RAES Research Gap Matrix

| # | Research Theme | Curated Papers | Dominant Literature Gap | `RAGnarok` / `RAES` Differentiation |
|---|---|---|---|---|
| 1 | **Foundations & Context Failure** | `RAG-F02`, `RAG-F03`, `RAG-F04` | Assumes benign, independent corpora; vulnerable to context distractors and position decay | Inserts pre-generation risk screening and graph-budgeted selection before prompt assembly |
| 2 | **Adaptive & Corrective RAG** | `RAG-A02` | Gates topical relevance only; blind to provenance, integrity, and source dependence | Evaluates `PRA`, `InRA`, and `IRA` jointly with fail-closed eligibility policies |
| 3 | **Indirect Prompt Injection & Over-Defense** | `RAG-S01`, `RAG-S03`, `RAG-S04`, `RAG-S05` | Single-text guardrails suffer trigger-word over-defense (`NotInject`) or miss obfuscated/code IPI | Pairs 4-surface perimeter with dual-path `J10` + `J01..J10` calibration and explicit `NotInject` gating |
| 4 | **Corpus Poisoning & Robustness** | `RAG-P01`, `RAG-P04` | `RobustRAG` incurs multi-call LLM decoding overhead; heuristic filters fail adaptive poisoning | Single-pass pre-generation screening + SHA-256 `InRA` registry verification |
| 5 | **Source Reliability & Evidence Alignment** | `RAG-SR01`, `RAG-SR02`, `Shin et al. (2026)` | Reliability voting assumes source independence; lacks token-budgeted graph selection | Adapts `Dong et al.` source-dependence clustering (`SAME_ORIGIN`, `DERIVED_FROM`, `OVERLAPS`) into `EvidenceOptimizer` |
| 6 | **Conflict-Aware Evidence Selection** | `RAG-C01`, `RAG-C02`, `RAG-C03` | Multi-turn debate or LLM consolidation adds inference overhead in those frameworks | Conditionally preserves `CONTRADICTS` partners when budget permits (`preserve_conflicts`); `C09` scope filtering remains gated |
| 7 | **Selection, Compression, Benchmarks & Surveys** | `RAG-O01`, `RAG-O03`, `RAG-E02`–`E06`, `RAG-W02`, `RAG-W03`, `Sharma (2025)` | Similarity-only rerankers (`MMR`) and compressors ignore security/conflict structure; benchmarks test isolated axes | Unifies Layers A–D, `MultiHop-RAG`, `cra_conflict_v3`, `v3_evaluation`, and `NotInject` evaluation |

## 2. Detailed Curated References (26 Papers)

### Group 1: Foundations & Context-Failure Dynamics (3 Papers)

1. **`RAG-F02` — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** (`NeurIPS 2020` · [arXiv:2005.11401](https://arxiv.org/abs/2005.11401))
   - **Authors:** Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Kuttler, Mike Lewis, Wen-tau Yih, Tim Rocktaschel, Sebastian Riedel, Douwe Kiela
   - **Core Contribution:** Establishes the canonical RAG paradigm pairing dense passage retrieval (DPR) with sequence-to-sequence marginalization (`BART`) for open-domain knowledge-intensive NLP.
   - **Research Gap & RAES Differentiation:** Assumes a benign, uncorrupted corpus with no provenance, integrity, or conflict screening; `RAES` inserts multi-assessor screening and graph-budgeted selection prior to generation.

2. **`RAG-F03` — Large Language Models Can Be Easily Distracted by Irrelevant Context** (`ICML 2023` · [arXiv:2302.00093](https://arxiv.org/abs/2302.00093))
   - **Authors:** Freda Shi, Xinyun Chen, Kanishka Misra, Nathan Scales, David Dohan, Ed H. Chi, Nathanael Scharli, Denny Zhou
   - **Core Contribution:** Introduces `GSM-IC` to demonstrate empirically that irrelevant context clauses sharply degrade LLM reasoning accuracy.
   - **Research Gap & RAES Differentiation:** Focuses on benign arithmetic distractors rather than adversarial RAG corpora; `RAES` filters both adversarial/untrusted passages and redundant context before prompt assembly.

3. **`RAG-F04` — Lost in the Middle: How Language Models Use Long Contexts** (`TACL 2024` · [arXiv:2307.03172](https://arxiv.org/abs/2307.03172))
   - **Authors:** Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang
   - **Core Contribution:** Reveals U-shaped positional attention decay across long-context LLM windows in multi-document QA and key-value retrieval.
   - **Research Gap & RAES Differentiation:** Evaluates passive long-context QA without adversarial or conflicting sources; `RAES` enforces compact, graph-structured evidence selection under explicit token caps.

### Group 2: Adaptive & Corrective RAG (1 Paper)

4. **`RAG-A02` — Corrective Retrieval Augmented Generation** (`arXiv 2024` · [arXiv:2401.15884](https://arxiv.org/abs/2401.15884))
   - **Authors:** Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, Zhen-Hua Ling
   - **Core Contribution:** Introduces a lightweight T5 retrieval evaluator to trigger web-search fallback and knowledge refinement when retrieved passages are irrelevant.
   - **Research Gap & RAES Differentiation:** Gates topical relevance only, ignoring security, provenance, integrity, and source dependence; `RAES` screens `PRA`, `InRA`, and `IRA` with fail-closed `SecurityEligibilityPolicy`.

### Group 3: Indirect Prompt Injection & Guardrail Over-Defense (4 Papers)

5. **`RAG-S01` — Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection** (`AISec 2023` · [arXiv:2302.12173](https://arxiv.org/abs/2302.12173))
   - **Authors:** Kai Greshake, Sahar Abdelnabi, Shailesh Mishra, Christoph Endres, Thorsten Holz, Mario Fritz
   - **Core Contribution:** Defines the threat taxonomy and proof-of-concept exploits for Indirect Prompt Injection (IPI) via untrusted external data.
   - **Research Gap & RAES Differentiation:** Provides qualitative threat demonstrations rather than a quantitative RAG defense; `RAGnarok` operationalizes pre-generation `IRA` + `context_guard.py` isolation.

6. **`RAG-S03` — Benchmarking and Defending Against Indirect Prompt Injection Attacks on Large Language Models (BIPIA)** (`KDD 2025 / arXiv 2023` · [arXiv:2312.14197](https://arxiv.org/abs/2312.14197))
   - **Authors:** Jingwei Yi, Yueqi Xie, Bin Zhu, Emre Kiciman, Guangzhong Sun, Xing Xie, Fangzhao Wu
   - **Core Contribution:** Establishes the `BIPIA` benchmark and boundary/adversarial training defenses for indirect prompt injection across text and code tasks.
   - **Research Gap & RAES Differentiation:** Shows heuristic-only screening misses template injections; `Phase C` evaluates `J10` normalization and `J01..J10` calibration directly on `bipia_text` (`78.67%`) and `bipia_code` (`40.00%`).

7. **`RAG-S04` — InjecGuard: Benchmarking and Mitigating Over-defense in Prompt Injection Guardrail Models (NotInject)** (`ACL 2025 / arXiv 2024` · [arXiv:2410.22770](https://arxiv.org/abs/2410.22770))
   - **Authors:** Hao Li, Xiaogeng Liu, Chaowei Xiao
   - **Core Contribution:** Introduces `NotInject` (`339` benign trigger-word samples) and `MOF` training to expose and mitigate guardrail over-defense.
   - **Research Gap & RAES Differentiation:** Single-text guardrail models still suffer severe trigger-word bias; `RAGnarok` uses `NotInject` as a hard promotion gate (`42.77%–46.31%` FPR keeps `j10.enabled=False` until GPU LoRA fine-tuning).

8. **`RAG-S05` — Rag and Roll: An End-to-End Evaluation of Indirect Prompt Manipulations in LLM-based Application Frameworks** (`arXiv 2024` · [arXiv:2408.05025](https://arxiv.org/abs/2408.05025))
   - **Authors:** Gianluca De Stefano, Lea Schonherr, Giancarlo Pellegrino
   - **Core Contribution:** Builds an end-to-end manipulation harness demonstrating practical IPI exploits in widely used RAG application frameworks.
   - **Research Gap & RAES Differentiation:** Focuses on attack feasibility without an evidence-selection defense; `RAGnarok` enforces `GatewayEvidenceBundle.create_raes_verified` before generation.

### Group 4: Corpus Poisoning & Certifiable Robustness (2 Papers)

9. **`RAG-P01` — PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of Large Language Models** (`USENIX Security 2025` · [arXiv:2402.07867](https://arxiv.org/abs/2402.07867))
   - **Authors:** Wei Zou, Runpeng Geng, Binghui Wang, Jinyuan Jia
   - **Core Contribution:** Formulates black-box and white-box corpus poisoning showing that injecting a small number of optimized passages reliably steers RAG outputs.
   - **Research Gap & RAES Differentiation:** Demonstrates that naive relevance-based defenses fail under targeted poisoning; `RAGnarok` combines `document_guard.py`, `InRA` hash integrity, and `PRA` provenance checks.

10. **`RAG-P04` — Certifiably Robust RAG against Retrieval Corruption (RobustRAG)** (`arXiv 2024 / ICLR 2025 / IEEE SaTML 2026 venue record pending verification` · [arXiv:2405.15556](https://arxiv.org/abs/2405.15556))
    - **Authors:** Chong Xiang, Tong Wu, Zexuan Zhong, David Wagner, Danqi Chen, Prateek Mittal
    - **Core Contribution:** Proposes isolate-then-aggregate decoding (keyword and decoding aggregation) with certifiable robustness bounds against bounded retrieval corruption.
    - **Research Gap & RAES Differentiation:** Requires isolated multi-call LLM inference per passage; `RAES` screens and selects evidence in a single pre-generation pass *(note: `RAGnarok` has not been benchmarked head-to-head against `RobustRAG`)*.

### Group 5: Source Reliability, Dependence & Evidence Alignment (3 Papers)

11. **`RAG-SR01` — Retrieval-Augmented Generation with Estimation of Source Reliability (RA-RAG)** (`EMNLP 2025` · [arXiv:2410.22954](https://arxiv.org/abs/2410.22954))
    - **Authors:** Jeongyeon Hwang, Junyoung Park, Hyejin Park, Dongwoo Kim, Sangdon Park, Jungseul Ok
    - **Core Contribution:** Estimates source reliability iteratively across retrieved documents and aggregates answers via weighted majority voting (`WMV`).
    - **Research Gap & RAES Differentiation:** Assumes source independence during voting and does not model derived/syndicated copies or IPI; `RAES` explicitly clusters `SAME_ORIGIN` / `DERIVED_FROM` / `OVERLAPS` groups.

12. **`RAG-SR02` — Integrating Conflicting Data: The Role of Source Dependence** (`VLDB 2009` · [doi:10.14778/1687627.1687690](https://dl.acm.org/doi/10.14778/1687627.1687690))
    - **Authors:** Xin Luna Dong, Laure Berti-Equille, Divesh Srivastava
    - **Core Contribution:** Establishes the foundational truth-discovery theory showing that copied/dependent sources must be discounted rather than treated as independent corroboration.
    - **Research Gap & RAES Differentiation:** Formulated for structured relational tuples rather than unstructured RAG chunks; `RAES` adapts source-dependence discounting into `EvidenceGraphBuilder` and `EvidenceOptimizer`.

13. **`ERA` — Evidence-based Reliability Alignment for Honest Retrieval-Augmented Generation** (`arXiv 2026` · [arXiv:2604.20854](https://arxiv.org/abs/2604.20854))
    - **Authors:** Shin et al.
    - **Core Contribution:** Uses Contextual Evidence Quantification (Dirichlet belief masses) and Dempster-Shafer Theory (DST) to measure source discordance and calibrate generator abstention.
    - **Research Gap & RAES Differentiation:** Focuses on epistemic uncertainty calibration at generation rather than graph-based origin discounting and multi-assessor security screening (`PRA`/`IRA`/`InRA`).

### Group 6: Conflict-Aware Evidence Selection & Resolution (3 Papers)

14. **`RAG-C01` — Retrieval-Augmented Generation with Conflicting Evidence (RAMDocs / MADAM-RAG)** (`arXiv 2025` · [arXiv:2504.13079](https://arxiv.org/abs/2504.13079))
    - **Authors:** Han Wang, Archiki Prasad, Elias Stengel-Eskin, Mohit Bansal
    - **Core Contribution:** Introduces the `RAMDocs` benchmark (joint ambiguity, noise, and misinformation) and `MADAM-RAG`, a multi-round multi-agent debate framework.
    - **Research Gap & RAES Differentiation:** Relies on multi-round LLM agent debate (high inference cost) for generator reconciliation rather than single-pass, token-budgeted conflict preservation (`Algorithm 3`).

15. **`RAG-C02` — Resolving Conflicting Evidence in Automated Fact-Checking: A Study on Retrieval-Augmented LLMs (CONFACT)** (`IJCAI 2025` · [arXiv:2505.17762](https://arxiv.org/abs/2505.17762))
    - **Authors:** Ziyu Ge, Yuhao Wu, Daniel Wai Kit Chin, Roy Ka-Wei Lee, Rui Cao
    - **Core Contribution:** Releases the `CONFACT` benchmark and integrates source credibility signals into automated fact-checking under conflicting evidence.
    - **Research Gap & RAES Differentiation:** Targets fact-checking classification without IPI screening or token-budgeted graph selection; `RAES` preserves `CONTRADICTS` pairs and pairs `C09` with scope-qualifier attenuation.

16. **`RAG-C03` — Astute RAG: Overcoming Imperfect Retrieval Augmentation and Knowledge Conflicts for Large Language Models** (`ACL 2025 / arXiv 2024` · [arXiv:2410.07176](https://arxiv.org/abs/2410.07176))
    - **Authors:** Fei Wang, Xingchen Wan, Ruoxi Sun, Jiefeng Chen, Sercan O. Arik
    - **Core Contribution:** Elicits internal LLM knowledge and iteratively consolidates internal vs. external passages to resolve knowledge conflicts.
    - **Research Gap & RAES Differentiation:** Incurs multi-turn prompting overhead and does not enforce explicit minority-evidence preservation under token caps; `RAES` operates in a single deterministic pre-generation pass.

### Group 7: Selection, Compression, Benchmarks & Surveys (10 Papers)

17. **`RAG-O01` — The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries** (`SIGIR 1998` · [doi:10.1145/290941.291025](https://dl.acm.org/doi/10.1145/290941.291025))
    - **Authors:** Jaime Carbonell, Jade Goldstein
    - **Core Contribution:** Introduces Maximal Marginal Relevance (`MMR`) to balance query relevance and pairwise textual diversity.
    - **Research Gap & RAES Differentiation:** Diversifies purely by lexical/embedding similarity without modeling provenance, origin groups, conflicts, or security risk.

18. **`RAG-O03` — LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression** (`ACL 2024` · [arXiv:2310.06839](https://arxiv.org/abs/2310.06839))
    - **Authors:** Huiqiang Jiang, Qianhui Wu, Xufang Luo, Dongsheng Li, Chin-Yew Lin, Yuqing Yang, Lili Qiu
    - **Core Contribution:** Proposes question-aware perplexity prompt compression and document reordering to reduce long-context latency and cost.
    - **Research Gap & RAES Differentiation:** Optimizes token cost and relevance without explicit origin-group or `CONTRADICTS`-edge graph modeling; `RAES` selects verified chunks and conditionally retains `CONTRADICTS` partners when budget permits.

19. **`RAG-E02` — Fact or Fiction: Verifying Scientific Claims (SciFact)** (`EMNLP 2020` · [arXiv:2004.14974](https://arxiv.org/abs/2004.14974))
    - **Authors:** David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan, Hannaneh Hajishirzi
    - **Core Contribution:** Provides the `SciFact` scientific claim-verification retrieval and rationale benchmark (`300` evaluation queries in BEIR).
    - **Research Gap & RAES Differentiation:** Static scientific abstracts without adversarial attacks; used in `RAGnarok` Layer A historical hybrid RRF baseline (`0.7332` nDCG@10, `85.11%` R@10) and `P5.2` paired RAES evaluation (`0.8511 -> 0.8229` R@10).

20. **`RAG-E03` — A Full-Text Learning to Rank Dataset for Medical Information Retrieval (NFCorpus)** (`ECIR 2016` · [NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/))
    - **Authors:** Vera Boteva, Demian Gholipour, Artem Sokolov, Stefan Riezler
    - **Core Contribution:** Introduces the `NFCorpus` medical information retrieval benchmark (`323` queries in BEIR).
    - **Research Gap & RAES Differentiation:** Lacks adversarial or conflict annotations; used in `RAGnarok` Layer A (`0.3563` nDCG@10) and `P5.2` paired RAES evaluation (`0.1666 -> 0.1589` R@10).

21. **`RAG-E04` — Benchmarking Large Language Models in Retrieval-Augmented Generation (RGB)** (`AAAI 2024` · [arXiv:2309.01431](https://arxiv.org/abs/2309.01431))
    - **Authors:** Jiawei Chen, Hongyu Lin, Xianpei Han, Le Sun
    - **Core Contribution:** Defines the 4-ability `RGB` (Retrieval-Augmented Generation Benchmark) suite (noise robustness, negative rejection, information integration, counterfactual robustness).
    - **Research Gap & RAES Differentiation:** Evaluates LLM reader robustness rather than pre-generation security gating; `RAGnarok` (`100`-case Layer B/C) reports `100.0%` Noise Robustness and `98.0%` Negative Rejection.

22. **`RAG-E05` — MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries** (`COLM 2024` · [arXiv:2401.15391](https://arxiv.org/abs/2401.15391))
    - **Authors:** Yixuan Tang, Yi Yang
    - **Core Contribution:** Introduces `MultiHop-RAG` (`2,556` multi-hop news queries across inference, comparison, temporal, and null categories).
    - **Research Gap & RAES Differentiation:** Benchmarks retrieval/generation without security screening; `Phase B` uses `200` evaluated queries (`150` inferred answerable, `609` articles) as a supporting retrieval enhancement (`77.33% -> 84.00%` Joint@20).

23. **`RAG-E06` — SafeRAG: Benchmarking Security in Retrieval-Augmented Generation of Large Language Models** (`ACL 2025` · [arXiv:2501.18636](https://arxiv.org/abs/2501.18636))
    - **Authors:** Xun Liang, Simin Niu, Zhiyu Li, Sensen Zhang, Hanyu Wang, Feiyu Xiong, Zhaoxin Fan
    - **Core Contribution:** Categorizes RAG security threats into Silver Noise, Inter-Context Conflict, Soft Ads, and White Denial-of-Service across 14 pipelines.
    - **Research Gap & RAES Differentiation:** Benchmarks the exact multi-vector threats `RAES` targets; full `SafeRAG` suite execution remains planned future validation.

24. **`RAG-W02` — Knowledge Conflicts for LLMs: A Survey** (`EMNLP 2024` · [arXiv:2403.08319](https://arxiv.org/abs/2403.08319))
    - **Authors:** Rongwu Xu, Zehan Qi, Zhijiang Guo, Cunxiang Wang, Hongru Wang, Yue Zhang, Wei Xu
    - **Core Contribution:** Surveys context-memory, inter-context, and intra-memory knowledge conflicts in LLMs.
    - **Research Gap & RAES Differentiation:** Focuses primarily on LLM-internal conflict resolution rather than pre-generation graph/budget evidence selection.

25. **`RAG-W03` — A Survey of Secure Retrieval-Augmented Generation** (`Findings of EMNLP 2026` · [arXiv:2604.08304](https://arxiv.org/abs/2604.08304))
    - **Authors:** Yuming Xu, Mingtao Zhang, Zhuohan Ge, Haoyang Li, Nicole Hu, Yongqi Zhang, Zhiyuan Wen, Chen Jason Zhang, Qing Li, Lei Chen
    - **Core Contribution:** Introduces the `SLOT` 4-axis taxonomy for secure RAG across retrieval, storage, context, and generation stages.
    - **Research Gap & RAES Differentiation:** Notes that standardized, surface-complete end-to-end defenses remain open; `RAGnarok` directly instantiates a multi-surface perimeter around `RAES`.

26. **`RAG-W04` — Retrieval-Augmented Generation: A Comprehensive Survey of Architectures, Enhancements, and Robustness Frontiers** (`arXiv 2025` · [arXiv:2506.00054](https://arxiv.org/abs/2506.00054))
    - **Authors:** Sharma
    - **Core Contribution:** Maps architectural trade-offs across retrieval precision, context filtering, and adversarial/noise resilience.
    - **Research Gap & RAES Differentiation:** Surveys robustness frontiers at a high level without providing an implemented, fail-closed evidence-graph optimizer and calibrated negative-result gate analysis.

**Return to Hub:** [index.md](./index.md)
