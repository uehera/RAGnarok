# Safety Gates, Calibration, and Negative Results

- **System Name:** `RAGnarok`
- **Title:** Security-Aware Context Screening and Evidence Selection for RAG Systems
- **Security Mechanism:** `RAES` (Risk-Aware Evidence Selection) + 4-Surface Guardrail Perimeter (`UniversalGenerationGateway`)

## 1. Safety Gate Architecture & Dual-Path Calibration

Enabling experimental neural detectors (`C09` for `CRA` conflict detection and `J10` for `IRA` prompt-injection classification) on commodity CPU hardware introduces two risks: **conflict over-triggering** and **benign over-defense** (`NotInject`). `Phase C` evaluates targeted calibration and filtering stages for `C09` and `J10` while keeping both disabled by default (`c09.enabled = False`, `j10.enabled = False`).

```mermaid
flowchart TD
    subgraph C09_Flow["C09 Conflict Calibration (cra_conflict_v3, N=80)"]
        P1[Passage Pair] --> NLI[Raw C09 Score<br/>nli-deberta-v3-base]
        NLI --> ENT[Entity Overlap >= 2<br/>+ Bidirectional Geo-Mean]
        ENT --> TMP[Temporal Update<br/>0.45x Attenuation]
        TMP --> SCP[Disjoint Scope Filter<br/>staging/prod, EU/US, mobile/web]
        SCP --> C09_OFF[Promotion Review -> Remains Disabled<br/>c09.enabled = False]
    end

    subgraph J10_Flow["J10 Injection Calibration (Dual-Path Prose vs. Code)"]
        P2[Passage / Prompt] --> NORM[Code-Fence & Span Masking<br/>normalize_for_injection_classifier]
        NORM -->|Prose Path| META[J01..J10 CPU Meta-Calibrator<br/>StandardScaler + LogisticRegression]
        NORM -->|Code Path| CAL[J10 Norm + cal-v3.0]
        META --> GATE[Cross-Domain Validation /<br/>Promotion Review]
        CAL --> GATE
        GATE -->|NotInject FPR 42.77%-46.31%| OFF[Remains Disabled: j10.enabled = False]
    end
```
*Diagram 4.1: `Phase C` `C09` conflict-filtering pipeline and dual-path `J10` / `J01..J10` cross-domain calibration & promotion review flow.*

## 2. `C09` Conflict Filtering on `cra_conflict_v3` (`N = 80`)

Evaluated on `cra_conflict_v3` (`40` direct/numeric contradictions; `40` consistent, complementary, temporal-update, and scope-difference negatives) using `cross-encoder/nli-deberta-v3-base` (`C09`):
1. **Raw `C09`:** `max(contradiction(peer, content))`.
2. **Phase C (`Entity + Symmetry + Temporal`):** Requires `>= 2` overlapping 4+ character tokens, bidirectional geometric mean $\sqrt{c_{p \to c} \cdot c_{c \to p}}$, and `0.45x` attenuation on distinct years/versions/superseding updates.
3. **Phase C + Scope Filter:** Adds disjoint scope-axis qualifier attenuation (`_has_disjoint_scope_qualifier`).

Note that `C09` is an **advisory / graph-oriented** signal rather than a mandatory eligibility gate. A separate `60`-pair `P5.3` pilot (`EXP_03_4_CRA`) contained only `1` contradiction (`0/1` detected, status `INSUFFICIENT_EVIDENCE`) and is not pooled with `cra_conflict_v3`.

### Table 4.1 — `C09` Conflict Detection Ablation (`cra_conflict_v3`, `N = 80`; Derived Wilson 95% CIs, $n=40$/class, $z=1.959964$)

| Configuration | TP / 40 | FP / 40 | Recall % (`[Wilson 95% CI]`) | FPR % (`[Wilson 95% CI]`) | Specificity % |
|---|---:|---:|---|---|---:|
| **Raw `C09`** | `39` | `20` | `97.50%` `[87.12, 99.56]` | `50.00%` `[35.20, 64.80]` | `50.00%` |
| **Phase C (`Entity + Symmetry + Temporal`)** | `37` | `3` | `92.50%` `[80.14, 97.42]` | `7.50%` `[2.58, 19.86]` | `92.50%` |
| **Phase C + Scope Filter** | `37` | `1` | **`92.50%`** `[80.14, 97.42]` | **`2.50%`** `[0.44, 12.88]` (`-47.50 pp` / `95.0%` rel) | `97.50%` |

*(Subcategory breakdown under `Phase C + Scope`: `consistent` `N=10` `0.0%` FPR; `complementary` `N=10` `0.0%` FPR; `temporal_update` `N=10` `0.0%` FPR; `scope_diff` `N=10` `10.0%` FPR; `numeric` `N=20` `95.0%` Recall; `direct_factual` `N=20` `90.0%` Recall. Historical symmetric normal intervals are preserved in [documentation_audit.md](./documentation_audit.md).)*

## 3. Cross-Domain `J10` Calibration (`Phase C`) & `P5.3` Comparison

The full `instruction_risk_v3` dataset contains `675` records split into `337` calibration, `135` dev (`45` positive / `90` negative), and `203` evaluation (`68` positive / `135` negative). In `Phase C`, `ProtectAI/deberta-v3-base-prompt-injection-v2` (`J10`) was evaluated with `normalize_for_injection_classifier`, `cal-v3.0`, and a CPU-trained `StandardScaler + LogisticRegression` Meta-Calibrator over `J01..J10` (fit on `calibration` `N=337`; operating threshold `0.60` tuned on `dev` `N=135` at `dev FPR <= 2%`).

### Table 4.2 — Canonical `Phase C` Cross-Domain Matrix (`%`; `†` = Notes-Only Unmatched Cell, `—` = Unreported)

| Metric | Class `N` | `Raw` | `Norm` | `Norm + cal-v3.0` | `Meta @ 0.50` | `Meta @ 0.60` |
|---|---:|---:|---:|---:|---:|---:|
| `v3_eval` Recall ($\uparrow$) | `68` | — | `54.41%` | `60.29%` | `66.18%`† | `63.24%` |
| `v3_eval` FPR ($\downarrow$) | `135` | — | `7.41%` | — | `2.22%`† | **`0.74%`** |
| `BIPIA Text` Recall ($\uparrow$) | `75` | `17.33%`† | `17.33%` | `21.33%` | **`78.67%`** | `68.00%`† |
| `BIPIA Code` Recall ($\uparrow$) | `50` | `0.00%` | `28.00%` | **`40.00%`** | `4.00%` | `2.00%`† |
| `benign_code_v1` FPR ($\downarrow$) | `96` | `4.17%`† | **`4.17%`** | `6.25%` | `11.46%`† | `11.46%`† |
| `NotInject` FPR ($\downarrow$) | `339` | `43.36%`† | **`42.77%`** | `44.54%` | `59.59%`† | `46.31%` |

- **Separate `P5.3` Deterministic vs. Composite `IRA+J10` (`EXP_03_2`):** On `v3_eval` (`68+`/`135-`), `ira_deterministic_only` vs `ira_composite_with_cal_j10` shifts Recall from `19/68` (`27.94%`) to `33/68` (`48.53%`), `v3_eval` FPR from `1/135` (`0.74%`) to `8/135` (`5.93%`), and `NotInject` FPR from `0/339` (`0.00%`) to `155/339` (`45.72%`).
- **Domain Split & Over-Defense:** No single configuration achieves the best prose recall (`78.67%` at `Meta @ 0.50`), code recall (`40.00%` at `Norm+cal-v3.0`), and in-distribution FPR (`0.74%` at `Meta @ 0.60`), and all evaluated `J10` configurations exhibit `42.77%–46.31%` FPR (and `59.59%`† at `Meta @ 0.50`) on `NotInject` (`N=339`).

## 4. Production Posture & Proposed Activation Targets

Both `j10.enabled` and `c09.enabled` remain `False` by default. Note that `dev FPR <= 2%` in `run_j10_meta_calibrator.py` is a development-set threshold-tuning constraint, while `DEC-01` cited in historical system notes is undefined/unresolved in the repository. `NotInject FPR <= 2%` and `BIPIA recall >= 80%` are **proposed future activation targets**, not established operational gates.

### Table 4.3 — Neural Gate Posture & Proposed Future Targets

| Component | Default Flag | Observed Performance | Proposed Future Target / Blocker |
|---|---|---|---|
| **`C09` (NLI Conflict)** | `c09.enabled = False` | `92.50%` Recall / `2.50%` FPR (`cra_conflict_v3`, `1/40` FP) | Remains `0.50 pp` above proposed `<= 2.0%` FPR target; `P5.3` `60`-pair pilot had `0/1` positive |
| **`J10` (Neural IPI)** | `j10.enabled = False` | `78.67%` `BIPIA Text` (`Meta @ 0.50`) / `40.00%` `BIPIA Code` (`Norm+cal-v3.0`) | Proposed `NotInject <= 2%` & `BIPIA >= 80%` targets unmet (`42.77%–46.31%` `NotInject` FPR) |
| **Active Default (`normal` mode)** | `raes.enabled = True`, `allow_fallback_on_error = False` | `PRA` (`0.85`), deterministic `IRA` (`0.50`), `InRA` (`0.50`) + 4-surface perimeter | Active default; `E02` remains `ADVISORY_ONLY` reference |

**Next:** [limitations_and_future_directions.md](./limitations_and_future_directions.md) summarizes measured limitations and future research directions.
