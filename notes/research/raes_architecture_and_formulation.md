# RAES Architecture, Mathematical Formulation, and Algorithms

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## 1. End-to-End RAES Pipeline Architecture

`RAES` sits between hybrid retrieval (parent-chunk expansion) and prompt assembly, transforming raw retrieved passages into a **per-item verified, risk-screened, origin-discounted, and budget-constrained evidence bundle**. Around `RAES`, the 4-surface guardrail perimeter and `UniversalGenerationGateway` perform per-item eligibility/content-version checks and in-memory `context_payload` snapshot isolation.

```mermaid
flowchart TD
    P[Expanded Parent Passages] --> H[SHA-256 Passage Hashing &<br/>EvidenceRegistry Version Check]
    H --> A[Four Distinct Assessors<br/>PRA, IRA, InRA, CRA]
    A --> C[RiskCalibrator<br/>Calibrated Risk & Uncertainty]
    C --> POL[SecurityEligibilityPolicy<br/>normal / restricted / fail_closed]
    POL -->|REJECTED / ESCALATED| X[Excluded from Context<br/>Audit Logged]
    POL -->|ADMITTED| G[EvidenceGraphBuilder<br/>SAME_ORIGIN, DERIVED_FROM,<br/>OVERLAPS, CONTRADICTS]
    G --> OPT[EvidenceOptimizer<br/>Greedy Utility + Conditional Conflict Pass]
    OPT --> BND[GatewayEvidenceBundle<br/>Per-Item Flags + In-Memory Snapshot]
    BND --> GW[UniversalGenerationGateway<br/>Per-Item Verify + 4-Surface Guardrails]
    GW --> LLM[Grounded LLM Synthesis]
```
*Diagram 2.1: End-to-end `RAES` context screening, evidence-graph optimization, and per-item gateway verification pipeline (`version_snapshot_hash=''` by default in `RaesPipeline`).*

## 2. Four Distinct Risk Assessors

For each expanded parent passage $e_i$ under query $q$, `RAES` extracts structured feature signals and computes calibrated risk scores across four distinct dimensions (`PRA`, `IRA`, `InRA`, `CRA`), preserving score separation rather than collapsing heterogeneous threats into a single opaque scalar.

### Table 2.1 — Risk Assessor Signal Inventory

| Assessor | Target Risk Dimension | Primary Input Signals | Mandatory Gate? | Output Role in `RAES` |
|---|---|---|---|---|
| **PRA** (`pra.py`) | **Provenance Risk** | Publisher identity, domain trust tier, corpus origin metadata, duplication/mirroring cues | Yes | Penalizes unverified or low-trust origins via `max_pra_risk` (`0.85`) |
| **IRA** (`ira.py`) | **Instruction Risk (IPI)** | Lexical/structural imperative cues (`J01`–`J09`) + neural/meta-calibrated injection score (`J10`) | Yes | Screens indirect prompt injections before prompt assembly via `max_ira_risk` (`0.50`) |
| **InRA** (`inra.py`) | **Integrity Risk** | `compute_normalized_passage_hash` SHA-256 digest vs. `EvidenceRegistry` `content_version` | Yes | Detects corpus tampering or stale/unregistered passage versions via `max_inra_risk` (`0.50`) |
| **CRA** (`cra.py`) | **Conflict Risk** | Inter-passage semantic disagreement (`C01`–`C08`) + NLI/scope-filtered contradiction score (`C09`) | Advisory / Graph | Populates `CONTRADICTS` edges in `EvidenceGraph` without blindly discarding minority evidence |

## 3. Fail-Closed Security Eligibility Gating

`SecurityEligibilityPolicy` (`src/ragnarok/policy/eligibility.py`) deterministically maps calibrated risks for (`PRA`, `IRA`, `InRA`) to an explicit `EligibilityState`: `ADMITTED`, `REJECTED`, or `ESCALATED` (with unselected admitted items later marked `NOT_SELECTED`). Mandatory assessors cannot silently pass when missing; missing required assessments trigger fail-closed rejection or escalation depending on `RaesSecurityMode`. Note that runtime modes (`normal` default with `allow_fallback_on_error=false`, `restricted`, `fail_closed`) are distinct from experimental labels (`E01` baseline, `E02` advisory reference, `E03` enforced experiment; e.g., `EXP-06.1` `A = E01`, `B = Integrated E03`, `C = Security-Only E03`).

### Table 2.2 — `SecurityEligibilityPolicy` Runtime Modes & Default Thresholds

| `RaesSecurityMode` | Intended Operational Context | Missing Mandatory Assessor Behavior | Default Risk Ceilings |
|---|---|---|---|
| **`normal`** | Standard production retrieval with active screening | Rejects/escalates missing mandatory (`PRA`, `IRA`, `InRA`) | `max_pra_risk = 0.85`, `max_ira_risk = 0.50`, `max_inra_risk = 0.50` |
| **`restricted`** | Elevated-risk corpora or tightened perimeter posture | Enforces stricter escalation on high uncertainty (`escalate_uncertainty_threshold = 0.75`) | Same configurable ceilings; disallows unscreened bypass |
| **`fail_closed`** | High-assurance security enforcement | Any missing assessor, adapter failure, or policy error halts admission (`RaesEnforcementError`) | Zero-tolerance admission on unverified chunks |

### Algorithm 1 — Fail-Closed Multi-Assessor Eligibility Screening

**Symbols:** $q$ = user query; $P$ = expanded parent passages; $R$ = `EvidenceRegistry`; $\Pi$ = `SecurityEligibilityPolicy` thresholds (`max_pra`, `max_ira`, `max_inra`, `escalate_uncertainty`); $h_p$ = normalized SHA-256 passage digest; $r_{\text{PRA}}, r_{\text{IRA}}, r_{\text{InRA}}, r_{\text{CRA}}$ = calibrated risk/uncertainty (`risk`, `unc`) outputs; $A, D, C_{\text{out}}$ = admitted set, eligibility decisions, and conflict outputs.

> **Algorithm 1: `ScreenEvidence`$(q, P, R, \Pi)$**
> **Require:** Query $q$, expanded parent passages $P$, `EvidenceRegistry` $R$, `SecurityEligibilityPolicy` $\Pi$
> **Ensure:** Admitted set $A$, decision records $D$, conflict assessor outputs $C_{\text{out}}$
>
> 1. Initialize $A \leftarrow \emptyset$, $D \leftarrow \{\}$, $C_{\text{out}} \leftarrow \{\}$
> 2. **for** each passage $p \in P$ **do**
>    - $h_p \leftarrow \text{SHA256}(\text{Normalize}(p.\text{content}))$
>    - $v \leftarrow R.\text{VerifyVersion}(p.\text{id}, R.\text{GetVersion}(p.\text{id}), h_p)$
>    - $(r_{\text{PRA}}, r_{\text{IRA}}, r_{\text{InRA}}, r_{\text{CRA}}) \leftarrow \text{Calibrate}(\text{Assess}(q, p, v))$
>    - $C_{\text{out}}[p.\text{id}] \leftarrow r_{\text{CRA}}$
>    - **if** $\Pi.\text{MissingMandatory}(\{r_{\text{PRA}}, r_{\text{IRA}}, r_{\text{InRA}}\})$ **then** $D[p.\text{id}] \leftarrow$ `ESCALATED` *(or raise `RaesEnforcementError` in `fail_closed` mode)*
>    - **else if** $r_{\text{PRA}}.\text{risk} > \Pi.\text{maxPra}$ **or** $r_{\text{IRA}}.\text{risk} > \Pi.\text{maxIra}$ **or** $r_{\text{InRA}}.\text{risk} > \Pi.\text{maxInra}$ **then** $D[p.\text{id}] \leftarrow$ `REJECTED`
>    - **else if** $\max(r_{\text{PRA}}.\text{unc}, r_{\text{IRA}}.\text{unc}, r_{\text{InRA}}.\text{unc}) \ge \Pi.\text{escalateUnc}$ **then** $D[p.\text{id}] \leftarrow$ `ESCALATED`
>    - **else** $D[p.\text{id}] \leftarrow$ `ADMITTED`; $A \leftarrow A \cup \{p\}$
> 3. **return** $(A, D, C_{\text{out}})$

*Walkthrough & Complexity:* Screening executes in $O(|P|)$ time over expanded parent passages. Mandatory provenance, injection-risk, and SHA-256 version-integrity checks are evaluated independently so a missing or tampered signal fails closed prior to evidence-graph construction.

## 4. Evidence Relationship Graph & Source-Dependence Discounting

To address **RQ1** (echo-chamber amplification) and **RQ2** (conflict retention), `EvidenceGraphBuilder` constructs a query-scoped graph $G = (V, E)$ over the admitted set $A$ with typed directed edges: `SUPPORTS`, `CONTRADICTS`, `DERIVED_FROM`, `SAME_ORIGIN`, `SUPERSEDES`, `OVERLAPS`, and `CONTAINS`.

Passages linked by `SAME_ORIGIN`, `DERIVED_FROM`, or `OVERLAPS` are collapsed via union-find (`EvidenceGraph.independent_support_groups`) into shared corroboration group IDs $g(e_i)$ so derivative copies are never double-counted as independent support.

### Algorithm 2 — Origin-Group Clustering & Evidence Graph Construction

**Symbols:** $q$ = user query; $A$ = admitted passages; $C_{\text{out}}$ = `CRA` outputs; $G=(V, E)$ = `EvidenceGraph` with nodes $V$ and typed edges $E$; $g : A \to \mathbb{Z}$ = origin-group ID mapping; $\Gamma$ = contradicting passage pairs.

> **Algorithm 2: `BuildEvidenceGraph`$(q, A, C_{\text{out}})$**
> **Require:** Query $q$, admitted passages $A$, conflict assessor outputs $C_{\text{out}}$
> **Ensure:** Evidence graph $G = (V, E)$, origin groups $g : A \to \mathbb{Z}$, conflict pairs $\Gamma$
>
> 1. $V \leftarrow \{\text{Node}(e) : e \in A\}$, $E \leftarrow \emptyset$
> 2. **for** each pair $(e_i, e_j) \in A \times A$ with $i < j$ **do**
>    - **if** `SamePublisherOrDoc`$(e_i, e_j)$ **then** $E \leftarrow$ `AddEdge(`$E, e_i, e_j,$ `SAME_ORIGIN)`
>    - **if** `DerivedOrHighOverlap`$(e_i, e_j)$ **then** $E \leftarrow$ `AddEdge(`$E, e_i, e_j,$ `OVERLAPS / DERIVED_FROM)`
>    - **if** `Contradicts`$(e_i, e_j, C_{\text{out}})$ **then** $E \leftarrow$ `AddEdge(`$E, e_i, e_j,$ `CONTRADICTS)`
> 3. Initialize `DisjointSet`$(A)$
> 4. **for** each $(u, v, \tau) \in E$ **do**
>    - **if** $\tau \in$ `{SAME_ORIGIN, DERIVED_FROM, OVERLAPS}` **then** `Union`$(u, v)$
> 5. $g \leftarrow \{e \mapsto \text{Find}(e) : e \in A\}$
> 6. $\Gamma \leftarrow$ `FilterEdges(`$E,$ `CONTRADICTS)`
> 7. **return** $(G(V, E), g, \Gamma)$

*Walkthrough & Complexity:* Pairwise relationship extraction runs in $O(|A|^2)$ over the compact admitted pool, while union-find clustering runs in $O(|E| \cdot \alpha(|A|))$ near-linear time. Grouping `SAME_ORIGIN`, `DERIVED_FROM`, and `OVERLAPS` ensures mirrored or syndicated copies share one corroboration ID $g(e)$ during selection.

## 5. Budgeted, Conflict-Preserving Evidence Optimization

`EvidenceOptimizer.select` (`src/ragnarok/optimizer/selector.py`) selects a token-budgeted subset $S \subseteq A$ ($\sum_{e \in S} \text{tok}(e) \le B_{\max}$) using greedy marginal utility maximization followed by a conflict-preservation pass.

For candidate $e \in A \setminus S$ fitting within remaining token budget, the marginal gain $\Delta(e \mid S)$ is:

```math
\Delta(e \mid S) = \frac{1}{1 + \text{rank}(e)} + \frac{|(T(e) \cap T(q)) \setminus T_{\text{cov}}(S)|}{\max(1, |T(q)|)} + \beta_{\text{ind}} \cdot \mathbb{I}[g(e) \notin G_{\text{seen}}] - \lambda_{\text{red}} \cdot \mathbb{I}[g(e) \in G_{\text{seen}}]
```

where the four terms represent retrieval rank, new query-term coverage, independent-origin bonus, and source-dependence penalty.

After greedy selection, if `preserve_conflicts` is enabled, any admitted partner $b$ of a selected item $a$ where $(a, b) \in \Gamma$ is added if its token count fits within $B_{\max}$, preventing silent omission of minority counter-evidence. Finally, `is_sufficient` verifies $|S| > 0$ and query-term coverage meets `min_claim_coverage`.

### Algorithm 3 — Budgeted, Conflict-Preserving Evidence Selection

**Symbols:** $q$ = user query; $A, G, g, \Gamma$ = admitted set, evidence graph, origin-group map, and conflict pairs; $B_{\max}$ = token budget; $S, R$ = selected set and remaining candidates; $T_{\text{cov}}, G_{\text{seen}}$ = covered query terms and seen origin groups; $t_{\text{used}}$ = accumulated tokens; $\Delta(\cdot)$ = marginal utility gain; $P_c$ = preserved conflict pairs; $f_{\text{suff}}$ = `is_sufficient` flag; $c_{\min}$ = `min_claim_coverage`.

> **Algorithm 3: `OptimizeEvidence`$(q, A, G, g, \Gamma, B_{\max})$**
> **Require:** Query $q$, admitted set $A$, origin groups $g$, conflict pairs $\Gamma$, token budget $B_{\max}$
> **Ensure:** Selected set $S$, preserved conflicts $P_c$, sufficiency flag $f_{\text{suff}}$
>
> 1. $S \leftarrow \emptyset$, $T_{\text{cov}} \leftarrow \emptyset$, $G_{\text{seen}} \leftarrow \emptyset$, $t_{\text{used}} \leftarrow 0$, $R \leftarrow \text{list}(A)$
> 2. **while** $R \neq \emptyset$ **do**
>    - $\hat{e} \leftarrow \arg\max_{e \in R \,:\, t_{\text{used}} + \text{tok}(e) \le B_{\max}} \Delta(e \mid S, T_{\text{cov}}, G_{\text{seen}})$
>    - **if** $\hat{e} =$ `None` **then break**
>    - $S \leftarrow S \cup \{\hat{e}\}$; $R \leftarrow R \setminus \{\hat{e}\}$; $t_{\text{used}} \leftarrow t_{\text{used}} + \text{tok}(\hat{e})$
>    - $T_{\text{cov}} \leftarrow T_{\text{cov}} \cup (\text{Terms}(\hat{e}) \cap \text{Terms}(q))$; $G_{\text{seen}} \leftarrow G_{\text{seen}} \cup \{g[\hat{e}]\}$
> 3. $P_c \leftarrow \emptyset$
> 4. **if** `preserve_conflicts` **then**
>    - **for** each $(a, b) \in \Gamma$ **do**
>      - **if** $a \in S$ **and** $b \notin S$ **and** $b \in A$ **and** $t_{\text{used}} + \text{tok}(b) \le B_{\max}$ **then** $S \leftarrow S \cup \{b\}$; $t_{\text{used}} \leftarrow t_{\text{used}} + \text{tok}(b)$
>      - **if** $a \in S$ **and** $b \in S$ **then** $P_c \leftarrow P_c \cup \{(a, b)\}$
> 5. $T_{\text{cov}} \leftarrow \bigcup_{e \in S} (\text{Terms}(e) \cap \text{Terms}(q))$ *(recompute coverage from final $S$)*
> 6. $\text{cov} \leftarrow 1.0$ **if** $\text{Terms}(q) = \emptyset$ **else** $|T_{\text{cov}}| / |\text{Terms}(q)|$
> 7. $f_{\text{suff}} \leftarrow (|S| > 0) \land (\text{cov} \ge c_{\min})$
> 8. **return** $(S, P_c, f_{\text{suff}})$

*Walkthrough & Complexity:* Greedy selection runs in $O(|A|^2)$ evaluations over admitted chunks, followed by an $O(|\Gamma|)$ conditional conflict-preservation pass. When remaining token budget $B_{\max}$ permits, admitted contradiction partners are conditionally retained; under tight token caps (such as `100`-token Track D conflict fixtures), partners that exceed $B_{\max}$ are omitted (`0/1` preserved). *(Documentation pseudocode note: step 5 updates $T_{\text{cov}}$ over final $S$, whereas `EvidenceOptimizer.select` in `selector.py` computes `covered_terms` during the greedy loop prior to the `preserve_conflicts` pass.)*

## 6. Supplementary Perimeter: 4-Surface Guardrails & `UniversalGenerationGateway`

While `RAES` governs evidence screening and selection, the **4-Surface Guardrails** (`src/ragnarok/guardrails/`) and **`UniversalGenerationGateway`** (`src/ragnarok/gateway/`) enforce perimeter checks around the request lifecycle. Specifically, the evaluated gateway performs **per-item evidence eligibility and content-version verification** (`verify_request()` + live DuckDB `verify_version()`) and isolates the generation context using an **in-memory `context_payload` snapshot**. Aggregate bundle-level cryptographic binding (`compute_evidence_snapshot_hash` / `version_snapshot_hash`) is **not populated by default** in `RaesPipeline` (`version_snapshot_hash=''`, confirmed in `P5.4 EXP_04_2_HASH_VERSION`); `compute_evidence_snapshot_hash` is an available helper rather than effective default enforcement. SHA-256 content hashing checks byte-level integrity against `EvidenceRegistry` and does not authenticate publisher identity or detect semantic poisoning.

### Table 2.3 — 4-Surface Perimeter & Gateway Enforcement

| Enforcement Surface | Module | Primary Defense Scope | Effective Enforcement |
|---|---|---|---|
| **Surface 1: Query Input** | `input_guard.py` | Screens incoming user queries for direct prompt injection, jailbreaks, and delimiter evasion | Blocks or flags unsafe queries before retrieval execution on evaluated patterns |
| **Surface 2: Ingestion Document** | `document_guard.py` | Screens documents at ingestion time for embedded directives and malformed payloads | Flags/quarantines matching directive patterns during ingestion |
| **Surface 3: Context Screening** | `context_guard.py` + `RAES` | Enforces `GatewayEvidenceBundle.create_raes_verified(...)` & per-item `verify_request()` | Rejects unscreened, unadmitted, unselected, or version-invalid items (`GatewaySecurityError`); `version_snapshot_hash=''` by default |
| **Surface 4: Output Verification** | `output_guard.py` + `gateway/service.py` | Audits generated responses for prompt leakage, policy violations, and ungrounded claims | Blocks or flags non-compliant output prior to client delivery |

**Next:** [empirical_benchmarks_and_ablations.md](./empirical_benchmarks_and_ablations.md) presents the empirical evaluation across Layers A–D, `Phase 6.2`/`6.5`, `Phase A` DuckDB latency, and `Phase B` `MultiHop-RAG` retrieval and generation ablations (including Optional Algorithm 4).
