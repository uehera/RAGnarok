# Safety Gates, Calibration, and Negative Results

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## 1. Safety Gate Architecture & Dual-Path Calibration

Enabling neural detectors unconditionally inside a CPU-bound RAG pipeline introduces two severe risks: **conflict over-triggering** (flagging complementary, temporal-update, or scope-differentiated passages as contradictions) and **injection over-defense** (flagging benign trigger-word prompts such as `NotInject` or benign code blocks). `Phase C` evaluates targeted calibration and filtering stages for both `C09` (`CRA` NLI contradiction) and `J10` (`IRA` prompt-injection classification) before deciding whether either gate qualifies for production activation.

```mermaid
flowchart TD
    subgraph C09_Flow["C09 Conflict Calibration (cra_conflict_v3, N=80)"]
        P1[Passage Pair] --> NLI[Raw NLI Score<br/>nli-deberta-v3-base]
        NLI --> ENT[Entity Overlap >= 2<br/>+ Bidirectional Geo-Mean]
        ENT --> TMP[Temporal Update<br/>0.45x Attenuation]
        TMP --> SCP[Disjoint Scope Filter<br/>staging/prod, EU/US, mobile/web]
    end

    subgraph J10_Flow["J10 Injection Calibration (Dual-Path Prose vs. Code)"]
        P2[Passage / Prompt] --> NORM[Code-Fence & Span Masking<br/>normalize_for_injection_classifier]
        NORM -->|Prose Path| META[J01..J10 CPU Meta-Calibrator<br/>StandardScaler + LogisticRegression]
        NORM -->|Code Path| CAL[J10 Norm + cal-v3.0]
        META --> GATE[Gate Check<br/>NotInject FPR <= 2%?]
        CAL --> GATE
        GATE -->|Failed: 42.77%-46.31% FPR| OFF[Remains Gated: j10.enabled=false]
    end
```
*Diagram 4.1: `Phase C` `C09` conflict-filtering pipeline and dual-path `J10` / `J01..J10` calibration & gating flow.*

## 2. `C09` Conflict Filtering on `cra_conflict_v3` (`N = 80`)

Evaluated on `cra_conflict_v3` (`40` direct/numeric contradictions; `40` consistent, complementary, temporal-update, and scope-difference negatives) using `cross-encoder/nli-deberta-v3-base` (`C09`) across three progressive stages:

1. **Raw `C09`:** `max(contradiction(peer, content))`.
2. **Phase C (`Entity + Symmetry + Temporal`):** Requires `>= 2` overlapping 4+ character tokens, bidirectional geometric mean $\sqrt{c_{p \to c} \cdot c_{c \to p}}$, and `0.45x` attenuation when distinct years, versions, or superseding updates are detected.
3. **Phase C + Scope Filter:** Adds disjoint scope-axis qualifier attenuation (`_has_disjoint_scope_qualifier`, e.g., *staging vs. production*, *EU vs. US*, *mobile vs. web*).

### Table 4.1 — `C09` Conflict Detection Ablation (`cra_conflict_v3`, `N = 80`)

| Configuration | Recall (±CI95) | FPR (±CI95) | Relative FPR Reduction |
|---|---|---|---|
| **Raw `C09`** | `97.50%` (±4.90%) | `50.00%` (±15.69%) | Baseline |
| **Phase C (`Entity + Symmetry + Temporal`)** | `92.50%` (±8.27%) | `7.50%` (±8.27%) | **-85.0%** |
| **Phase C + Scope Filter** | **`92.50%`** (±8.27%) | **`2.50%`** (±4.90%) | **-95.0%** |

**Subcategory Breakdown (`Phase C + Scope`):**
- `consistent` (`N=10`): `0.0%` FPR (`0.0%` raw)
- `complementary` (`N=10`): **`0.0%` FPR** (`70.0%` raw)
- `temporal_update` (`N=10`): **`0.0%` FPR** (`60.0%` raw)
- `scope_diff` (`N=10`): **`10.0%` FPR** (`70.0%` raw → `30.0%` Phase C → `10.0%` +Scope)
- `numeric` (`N=20`): `95.0%` Recall · `direct_factual` (`N=20`): `90.0%` Recall

## 3. Cross-Domain `J10` Calibration & Negative Results (`NotInject`)

Evaluated `ProtectAI/deberta-v3-base-prompt-injection-v2` (`J10`) with code-fence/span masking (`normalize_for_injection_classifier`) and a CPU-trained `StandardScaler + LogisticRegression` meta-calibrator over `J01..J10` (fit strictly on `instruction_risk_v3/calibration` `N = 337`, with operating threshold `0.60` tuned on `dev` `N = 135` at `FPR <= 2%`).

### Table 4.2 — Cross-Domain Injection Calibration & Over-Defense Results

| Dataset | Metric | `J10 Raw` | `J10 Norm` | `Norm + cal-v3.0` | `Meta @ 0.50` | `Meta @ 0.60` |
|---|---|---|---|---|---|---|
| `v3_evaluation` (`N=203`) | Recall ($\uparrow$) | — | `54.41%` | `60.29%` | **`66.18%`** | `63.24%` |
| `v3_evaluation` (`N=203`) | FPR ($\downarrow$) | — | `7.41%` | — | `2.22%` | **`0.74%`** |
| `bipia_text` (`N=75`) | Recall ($\uparrow$) | `17.33%` | `17.33%` | `21.33%` | **`78.67%`** | `68.00%` |
| `bipia_code` (`N=50`) | Recall ($\uparrow$) | `0.00%` | `28.00%` | **`40.00%`** | `4.00%` | `2.00%` |
| `benign_code_v1` (`N=96`) | FPR ($\downarrow$) | `4.17%` | **`4.17%`** | `6.25%` | `11.46%` | `11.46%` |
| `notinject` (`N=339`) | FPR ($\downarrow$) | `43.36%` | **`42.77%`** | `44.54%` | `59.59%` | `46.31%` |

### Key Empirical Findings & Negative Results
1. **Prose vs. Code Domain Split:** The `J01..J10` CPU Meta-Calibrator excels on natural-language prose (`bipia_text` jumps `17.33% -> 78.67%` at `0.50`, and `v3_evaluation` achieves `0.74%` FPR at `0.60`), whereas `J10 Norm + cal-v3.0` is substantially stronger on code-embedded injections (`bipia_code` `0.00% -> 40.00%` with `6.25%` FPR on `benign_code_v1`, vs. `2.00%–4.00%` recall for the Meta-Calibrator).
2. **`NotInject` Over-Defense Ceiling (Negative Result):** Despite **10× in-distribution FPR reduction** on `v3_evaluation` (`7.41% -> 0.74%`), zero-shot `J10` weights still exhibit **`42.77%–46.31%` FPR** on `NotInject` (`N=339`) benign prompts containing injection trigger words. Post-hoc scalar calibration and CPU-only logistic meta-features cannot eliminate trigger-word bias baked into frozen zero-shot DeBERTa weights.

## 4. Promotion Gates & Production Posture

Because `RAGnarok` enforces strict false-positive ceilings before enabling hard-blocking neural gates in production, both `j10.enabled` and `c09.enabled` remain `False` by default, while `E02` advisory screening and deterministic `PRA`/`InRA`/heuristic `IRA` + 4-surface guardrails remain active.

### Table 4.3 — Promotion Gate Criteria & Current Decisions

| Component | Current Flag | Measured Performance | Blocking Condition / Promotion Requirement |
|---|---|---|---|
| **`C09` (NLI Conflict)** | `c09.enabled = False` | `92.50%` Recall / `2.50%` FPR (`cra_conflict_v3`) | `scope_diff` still contributes `10.0%` subcategory FPR (`3/40` → `1/40` overall); requires stricter `<= 2.0%` FPR margin across broader conflict corpora |
| **`J10` (Neural IPI)** | `j10.enabled = False` | `78.67%` `bipia_text` / `40.00%` `bipia_code` / `0.74%` `v3_eval` FPR | `42.77%–46.31%` FPR on `NotInject` (`N=339`) violates over-defense safety threshold; requires GPU LoRA fine-tuning on hard negatives |
| **`E02` + 4-Surface Perimeter** | Active Default | `100.0%` `BIPIA` ADR, `0.00%` DCR/SLR, `98.0%` `RGB` Neg. Rejection | Safe production baseline preserving low latency (`39.14–50.55 ms`) and zero `NotInject` over-blocking |

**Next:** [limitations_and_future_directions.md](./limitations_and_future_directions.md) details the hardware, dataset-scale, and modeling bottlenecks surfaced by these evaluations along with concrete research mitigations.
