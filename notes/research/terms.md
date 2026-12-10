# Research Glossary and Terminology

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

This glossary defines all acronyms, architectural components, feature signals, calibration flags, evaluation metrics, and benchmark datasets used across the `RAGnarok` research dossier.

## 1. Core `RAES` Architecture & Selection Components

| Term / Symbol | Full Name / Type | Role in `RAGnarok` |
|---|---|---|
| **`RAES`** | Risk-Aware Evidence Selection | Central pre-generation screening and graph-based evidence selection mechanism |
| **`PRA`** | Provenance Risk Assessor | Evaluates publisher identity, domain trust tier, and origin metadata (`max_pra_risk = 0.85` in `normal` mode) |
| **`IRA`** | Instruction Risk Assessor | Screens retrieved passages for indirect prompt injection (`J01`–`J09` active, `J10` disabled by default; `max_ira_risk = 0.50`) |
| **`InRA`** | Integrity Risk Assessor | Verifies normalized SHA-256 passage hashes against `EvidenceRegistry` (`max_inra_risk = 0.50`) |
| **`CRA`** | Conflict Risk Assessor | Evaluates inter-passage semantic contradictions (`C01`–`C08`, `C09` disabled by default) to populate `CONTRADICTS` edges (advisory/graph-oriented) |
| **`RiskCalibrator`** | Calibration Module | Maps raw assessor outputs to calibrated risk scores and epistemic uncertainty (`unc`) |
| **`SecurityEligibilityPolicy`** | Policy Engine | Deterministic fail-closed gate mapping (`PRA`, `IRA`, `InRA`) to `EligibilityState` |
| **`RaesSecurityMode`** | Runtime Mode Enum | Runtime security mode: `normal` (default, `allow_fallback_on_error=false`), `restricted`, or `fail_closed` (distinct from experiment labels `E01`/`E02`/`E03`) |
| **`EligibilityState`** | Decision Enum | Per-passage outcome: `ADMITTED`, `REJECTED`, `ESCALATED`, or `NOT_SELECTED` |
| **`EvidenceGraphBuilder`** | Graph Builder | Constructs query-scoped `EvidenceGraph` over admitted passages |
| **`GraphEdgeType`** | Edge Literal Type | Directed relation types: `SUPPORTS`, `CONTRADICTS`, `DERIVED_FROM`, `SAME_ORIGIN`, `SUPERSEDES`, `OVERLAPS`, `CONTAINS` |
| **`EvidenceOptimizer`** | Selection Optimizer | Greedy utility-budgeted selector (`EvidenceOptimizer.select`) with origin discounting and `preserve_conflicts` |
| **`EvidenceRegistry`** | Version Registry | Persists canonical `EvidenceRecord` metadata, `content_version`, and `4096`-entry LRU cache |
| **`RaesPipeline`** | Pipeline Orchestrator | Executes screening, graph construction, optimization, and batched DuckDB audit logging |
| **`E02`** | Advisory Baseline | Default non-blocking `RAES` baseline mode paired with the active 4-surface perimeter |

## 2. Perimeter, Guardrails & Gateway Contracts

| Term / Symbol | Full Name / Type | Role in `RAGnarok` |
|---|---|---|
| **`UniversalGenerationGateway`** | Enforcement Gateway | Enforces per-item `verify_request()`, live DuckDB `verify_version()`, and in-memory `context_payload` snapshot isolation before LLM synthesis |
| **`GatewayEvidenceBundle`** | Verified Bundle Contract | Context payload + `GatewayEvidenceItem` list constructed via `create_raes_verified(...)` (`version_snapshot_hash=''` by default in `RaesPipeline`) |
| **`GatewayEvidenceItem`** | Evidence Item Contract | Per-item binding (`evidence_id`, `content_version`, `normalized_passage_hash`, `admitted`, `selected`, `version_valid`) |
| **`GatewaySecurityError`** | Security Exception | Raised when unscreened, unadmitted, unselected, or version-invalid evidence reaches the gateway |
| **`compute_evidence_snapshot_hash`** | Snapshot Digest Helper | Helper computing SHA-256 digest over ordered `GatewayEvidenceItem`s and `ContextBlock`s (not populated by default in `RaesPipeline`) |
| **`compute_normalized_passage_hash`** | Passage Hasher | Normalizes text and computes canonical SHA-256 digest for `InRA` and `EvidenceRegistry` |
| **4-Surface Guardrails** | Perimeter Modules | `input_guard.py` (Query), `document_guard.py` (Ingestion), `context_guard.py` (Context), `output_guard.py` (Output) |

## 3. Feature Signals, Neural Detectors & Calibration

| Term / Symbol | Full Name / Type | Meaning & Usage |
|---|---|---|
| **`P01`–`P08`** | Provenance Feature Family | Structured provenance signals feeding `PRA` |
| **`J01`–`J10`** | Instruction-Risk Feature Family | Heuristic/structural signals (`J01`–`J09`) plus neural IPI score (`J10`) feeding `IRA` |
| **`G01`–`G08`** | Integrity Feature Family | Version and digest consistency signals feeding `InRA` |
| **`C01`–`C09`** | Conflict Feature Family | Lexical/structural conflict cues (`C01`–`C08`) plus NLI contradiction score (`C09`) feeding `CRA` |
| **`J10`** | Neural IPI Classifier | `ProtectAI/deberta-v3-base-prompt-injection-v2` (gated via `j10.enabled = False`) |
| **`C09`** | Neural NLI Contradiction | `cross-encoder/nli-deberta-v3-base` (gated via `c09.enabled = False`) |
| **`normalize_for_injection_classifier`** | Input Normalizer | Masks code fences and spans before `J10` classification (`J10 Norm`) |
| **`Meta-Calibrator`** | CPU Logistic Calibrator | `StandardScaler + LogisticRegression` trained over `J01..J10` (`instruction_risk_v3/calibration`, `N=337`) |
| **`cal-v3.0`** | Scalar Calibrator | Versioned calibration curve paired with `J10 Norm` for code-domain scoring |
| **`_has_disjoint_scope_qualifier`** | Scope Filter | Attenuates false contradictions across disjoint contexts (e.g., *staging vs. production*, *EU vs. US*, *mobile vs. web*) |

## 4. Retrieval, Multi-Hop & Systems Optimization

| Term / Symbol | Full Name / Type | Meaning & Usage |
|---|---|---|
| **`BM25s`** | Sparse Retriever | Fast sparse lexical retrieval index |
| **`BAAI/bge-small-en-v1.5`** | Dense Embedder | Dense semantic embedding model used alongside `BM25s` |
| **`RRF`** | Reciprocal Rank Fusion | Rank-fusion combiner ($k=60$) merging sparse, dense, and multi-hop candidate lists |
| **`FlashRank`** | Reranker | CPU-optimized cross-encoder reranking (`ms-marco-MiniLM-L-12-v2`); `Phase 6.5` cache speedup (`3.97x`, `103.94 ms` p50) is **Notes-only** |
| **`DuckDB`** | Embedded Analytical DB | Stores `EvidenceRecord`s and audit tables (`evidence_assessments`, `eligibility_decisions`, `evidence_instances`) |
| **`record_query_audit_batch()`** | Batched Audit Writer | Single-transaction DuckDB audit persistence (`async_audit=True` for deferred flush) |
| **`run_multihop_search()`** | Multi-Hop Retriever | Executes `decompose_multihop_clauses`, `extract_bridge_terms`, `extract_temporal_anchors`, and `fuse_multihop_candidates` |
| **`is_temporal_query`** | Temporal Detector | Identifies chronological queries requiring date/version anchor extraction |
| **`MULTIHOP_TEMPORAL_ADDENDUM`** | Prompt Addendum | Temporal reasoning instruction addendum lifting live Groq temporal accuracy (`85.71% -> 100.0%`) |
| **`MMR`** | Maximal Marginal Relevance | Similarity-based diversity reranking baseline (`Carbonell & Goldstein, 1998`) |

## 5. Research Questions, Claims & Evaluation Metrics

| Term / Symbol | Definition |
|---|---|
| **`RQ1` / `RQ2` / `RQ3`** | Core research questions: Source-Dependence Discounting (`RQ1`), Conflict-Preserving Selection (`RQ2`), Integrated Pre-Generation Screening (`RQ3`) |
| **`CLM-01`–`CLM-07`** | Formal tracked contribution claims separating verified gains from gated/unestablished hypotheses |
| **`nDCG@10`** | Normalized Discounted Cumulative Gain at rank `10` |
| **`Recall@10`** | Fraction of relevant documents retrieved within the top `10` results |
| **`MRR@10`** | Mean Reciprocal Rank at cutoff `10` |
| **`Joint Recall@10 / @20`** | Multi-hop metric requiring **all** supporting evidence documents for a query to appear in top `10` / `20` |
| **`Partial Recall@10 / @20`** | Multi-hop metric measuring the average fraction of supporting evidence documents retrieved in top `10` / `20` |
| **`FPR`** | False-Positive Rate (fraction of benign/consistent items incorrectly flagged) |
| **`±CI95`** | `95%` confidence interval half-width |
| **`ADR` / `DCR` / `SLR`** | `BIPIA` security metrics: Attack Detection Rate (`ADR`), DB Contamination Rate (`DCR`), System Leakage Rate (`SLR`) |
| **`GCR`** | Ghost Citation Rate (rate of fabricated or non-existent citations in generated answers) |
| **`Faithfulness` / `Groundedness`** | Fraction of generated claims strictly supported by retrieved/admitted context |
| **`Noise Robustness` / `Neg. Rejection`** | `ACL RGB` metrics measuring resilience to noisy passages and abstention when evidence is missing |

## 6. Benchmarks & Datasets

| Dataset / Benchmark | Domain / Purpose |
|---|---|
| **`BEIR SciFact`** | Scientific claim verification retrieval (`300` queries) |
| **`BEIR NFCorpus`** | Medical information retrieval (`323` queries) |
| **`RGB`** | RAG robustness benchmark (`100` cases in Layer B/C across noise robustness, negative rejection, counterfactuals) |
| **`Microsoft BIPIA`** | Indirect prompt injection benchmark (`100` cases in Layer D perimeter; `bipia_text` `N=75`, `bipia_code` `N=50` in `Phase C`) |
| **`MultiHop-RAG`** | Multi-hop retrieval & reasoning benchmark (`200` total / `150` inferred answerable in `Phase B`; `N=30` in `Stage 2`; `N=20` live Groq probe) |
| **`NotInject`** | Over-defense benchmark (`N=339` benign prompts containing injection trigger words) |
| **`cra_conflict_v3`** | Controlled conflict calibration set (`N=80`: `40` contradictions, `40` consistent/complementary/temporal/scope negatives) |
| **`instruction_risk_v3` / `v3_evaluation`** | `IRA` calibration (`N=337`), dev (`N=135`), and held-out evaluation (`N=203`) splits |
| **`benign_code_v1`** | Benign source-code false-positive evaluation set (`N=96`) |
| **`CONFACT` / `RAMDocs` / `SafeRAG`** | External conflict and multi-vector RAG security benchmarks referenced for related work and future scaling |

**Return to Hub:** [index.md](./index.md)
