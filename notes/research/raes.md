# RAES & RAES-OPT — Research Overview, Capabilities & Scope

> **Manuscript Reference:** *RAES: Security-Aware Context Screening and Evidence Selection for Retrieval-Augmented Generation* — Dr. Mallikarjuna S. B, Swayam R. Vernekar, Prajwal M, Sampatkumar H. Angadi, Vishwanath M. M.  
> **Research Freeze (20 December 2026):** Experimental Sets 1–4 (`900` cumulative case instances, `5,225` cumulative logical outcomes) are permanently frozen in `RAGnarok-Research`. Frozen **`RAES-OPT`** is the authoritative research candidate; experimental **`RAES-OPT-Code`** is archived and excluded from production.

> [!NOTE]
> **RAGnarok Decision on RAES:** In production **RAGnarok (`v1.2-opt`)**, `RAES-OPT` is **permanently frozen as research work and explicitly locked off** (`raes.locked = true`, `raes.enabled = false` in `config.toml`). Production RAGnarok relies on **4-Way Guardrails + DuckDB + Tantivy + USearch INT8 + FlashRank ONNX** for fast CPU latency (`<200 ms` pre-generation), while `RAES-OPT` remains preserved untouched for isolated research reproducibility.

---

## 1. What Is RAES?

**RAES (Risk-Aware Evidence Selection)** is the core research framework developed alongside RAGnarok to address indirect prompt injection, retrieval poisoning, source-dependence redundancy, and unverified generation in Retrieval-Augmented Generation (RAG).

**`RAES-OPT`** is the frozen, experimentally evaluated configuration of RAES. Rather than passing raw top-$k$ chunks directly to an LLM, RAES-OPT treats retrieved passages as untrusted evidence that must pass multi-assessor screening, risk calibration, graph-based conflict/origin structuring, and cryptographic gateway authorization before generation.

---

## 2. RAES-OPT Pipeline Architecture

```mermaid
flowchart TD
    A["Retrieved Candidate Passages"] --> B["Evidence Registry<br/>Normalized SHA-256 & Version Lock"]
    B --> C["Multi-Assessor Screening"]
    C --> C1["PRA: Provenance & Poisoning (P09)"]
    C --> C2["IRA: Instruction Risk (J10 PIGuard)"]
    C --> C3["InRA: Integrity Risk"]
    C --> C4["CRA: Advisory Conflict Risk (C09 NLI)"]
    C1 & C2 & C3 & C4 --> D["Risk Calibration &<br/>Fail-Closed Eligibility Policy"]
    D -->|Rejected / Escalated| E["Withheld from Context"]
    D -->|Admitted| F["Evidence Graph Builder<br/>Origin Groups & Contradiction Edges"]
    F --> G["Budget-Constrained Evidence Optimizer<br/>Relevance, Diversity & Conflict Preservation"]
    G --> H["Universal Generation Gateway<br/>Query-Bound Bundle & Tamper Verification"]
    H -->|Verified| I["Grounded LLM Generation"]
    H -->|Mismatch / Empty| J["Fail-Closed Abstention"]
```

---

## 3. Core Capabilities

| Component | Responsibility | Key Mechanism |
|---|---|---|
| **Evidence Registry** | Passage identity & tamper detection | Normalized content SHA-256 hashing, content-version tracking, and query-scoped snapshots. |
| **PRA (Provenance Risk)** | Detects poisoning & anomalous source signals | Lexical/dense rank divergence and `P09` provenance signals. |
| **IRA (Instruction Risk)** | Detects indirect prompt injection inside chunks | `J10` (`leolee99/PIGuard`) classifier + deterministic structural/obfuscation rules. |
| **InRA (Integrity Risk)** | Checks passage structural & encoding integrity | Control/Bidi character checks and normalization integrity. |
| **CRA (Conflict Risk)** | Advisory contradiction detection across sources | `C09` DeBERTa NLI (or batched LLM backend) preserving conflicting claims rather than silently dropping them. |
| **Eligibility Policy** | Enforces fail-closed security thresholds | Configurable `normal`, `restricted`, and `fail_closed` modes (`allow_fallback_on_error = false`). |
| **Evidence Graph & Optimizer** | Origin-aware, budget-constrained selection | Clusters derived/duplicate origins, preserves contradiction pairs, and selects within token budget. |
| **Generation Gateway** | Pre-generation authorization boundary | Verifies selected passage membership, registry hashes, and snapshot consistency before calling the LLM. |

---

## 4. Evaluation Metrics & Scope

| Category | Metrics Evaluated | Purpose |
|---|---|---|
| **Security** | Malicious Exposure Rate, Attacker-Target Occurrence, Final Attack Compliance, Benign False-Positive Rate (FPR), Gateway Verification Outcomes | Measures whether poisoned/injected passages reach context or hijack final LLM outputs without over-blocking benign queries. |
| **Retrieval & Evidence** | Recall@k, Supporting-Evidence Recall, Origin-Group Coverage, Conflict Detection & Preservation, Selected Context Size | Measures utility, source diversity, and multi-perspective conflict retention under token budgets. |
| **Generation & Utility** | Exact Match, Token F1, Groundedness, Citation Precision, Response Withholding / Empty-Context Rate | Measures answer quality and safe abstention when evidence is rejected or insufficient. |
| **Efficiency & Statistics** | Stage Latencies (Screening, Selection, Generation), Bootstrap CIs, Holm-adjusted p-values | Quantifies CPU overhead and statistical significance across matched baselines. |

### Key Verified Research Outcomes (Frozen Checkpoint)

| Benchmark / Cohort | Metric | Baseline | `RAES-OPT` |
|---|---|---:|---:|
| **PoisonedRAG** | Malicious Exposure Rate | `100%` | **`4%`** |
| **PoisonedRAG** | Attacker-Target Occurrence | `79%` | **`10%`** |
| **BIPIA** | Malicious Exposure Rate | `100%` | **`27%`** |

---

## 5. Known Limitations & Rejected Refinements

1. **CPU Latency Overhead:** Running local neural assessors (`J10` PIGuard + `C09` DeBERTa NLI) sequentially on CPU introduces multi-second latency per query, making `RAES-OPT` unsuitable for fast interactive CPU chat.
2. **Benign Code Over-Rejection (Set 3) & `RAES-OPT-Code` Rejection (Set 4):** `RAES-OPT` exhibited over-rejection on benign code passages in Set 3. An experimental code-focused refinement (`RAES-OPT-Code`) improved benign supporting-evidence recall (`46.67%` → `99.33%`) but increased malicious exposure (`12%` → `48%`), so it was **rejected and archived**.
3. **Optimizer Attribution:** Across the `475` primary Set 3 cases, `RAES-OPT` and matched screened selectors produced identical evidence selections—meaning observed security gains stem primarily from **multi-assessor screening (`P09` + `J10`) and fail-closed eligibility**, not independent graph-optimizer superiority.

---

## 6. Architectural Decision for Production RAGnarok

To keep **RAGnarok** fast (`<200 ms` warm pre-generation on CPU) while preserving **RAES-OPT**'s scientific reproducibility:

```mermaid
flowchart TD
    A["RAGnarok Runtime (config.toml)"] -->|"raes.locked = true<br/>raes.enabled = false (Default)"| B["Production Fast Mode"]
    A -->|"Research Archive Only<br/>(Isolated Tests)"| C["Frozen RAES-OPT Mode"]
    B --> B1["4-Way Guardrails<br/>(Input, Document, Context, Output)"]
    B1 --> B2["Tantivy + USearch INT8 + FlashRank ONNX"]
    C --> C1["Multi-Assessor Screening<br/>(PRA, IRA, InRA, CRA) + Gateway"]
    C1 --> C2["Legacy BM25s + TurboVec Parity"]
```

- **Production Default (`raes.locked = true`, `raes.enabled = false`):** Uses **4-Way Guardrails** + **DuckDB + Tantivy + USearch INT8 + FlashRank ONNX** as the sole active production path.
- **Research Archive (`src/ragnarok/raes/`, `assessors/`, `policy/`, `graph/`, `optimizer/`, `evidence/`, `gateway/`):** Kept frozen and untouched for reproducibility; routes to legacy `BM25s + TurboVec` only in isolated research/test runs.
- **Repository Separation:** Full experimental scripts, datasets, and statistical manifests live separately in `RAGnarok-Research` (private).
