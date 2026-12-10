# Context Assembly, Token Budgeting & RAES Selection

RAGnarok's **Context & Governance Layer** (`src/ragnarok/context/`, `src/ragnarok/raes/`, `src/ragnarok/guardrails/context_guard.py`) converts ranked `ChildResultCandidate` hits into a **verified, budgeted, citation-mapped `AssembledContextPayload`** ready for grounded LLM synthesis.

Rather than blindly stuffing raw child chunks into a prompt, this stage solves three core failure modes: **fragmented context**, **in-flight Indirect Prompt Injection (IPI)**, and **unverified/tampered evidence**.

---

## 1. End-to-End Context Assembly & RAES Flow

```mermaid
flowchart TD
    CAND["Ranked Child Candidates<br>(from Retrieval / Reranker)"] --> EXP["1. ParentContextExpander<br>• Deduplicate by parent_chunk_id<br>• Batch DuckDB Lookup (4096-LRU Cached)<br>• Preserve best_child_rank"]

    EXP --> CGUARD{"2. ContextSecurityGuard<br>(enable_context_screening=true)"}
    CGUARD -- "Malicious Passage (drop)" --> DROP["Drop Compromised Parent<br>(Log Threat Telemetry)"]
    CGUARD -- "Clean / Screened" --> RAES_CHK{"config.raes.enabled?"}

    RAES_CHK -- "False" --> BUD
    RAES_CHK -- "True (Default)" --> RAES["3. RaesPipeline<br>• Feature Extraction (P, J, G, C)<br>• 4 Assessors: PRA, IRA, InRA, CRA<br>• SecurityEligibilityPolicy (normal | restricted | fail_closed)<br>• EvidenceGraphBuilder + EvidenceOptimizer"]

    RAES -- "Error & allow_fallback=false" --> FAIL["Raise RaesUnavailableError /<br>RaesFallbackBlockedError (Fail-Closed)"]
    RAES -- "Admitted & Selected" --> AUDIT["EvidenceRegistry Audit<br>• record_query_audit_batch() (Single TX)<br>• Assign content_version + snapshot_hash"]

    AUDIT --> BUD["4. TokenBudgetEngine<br>• Greedy Rank-Ordered Packing<br>• Whole-Parent Cap (max_tokens=4000)"]
    BUD --> FMT["5. ContextFormatter<br>• Format [Source 1], [Source 2] Blocks<br>• Build provenance_map<br>• Attach GatewayEvidenceBundle"]
```

---

## 2. Parent Window Expansion (`ParentContextExpander`)

Child chunks (`500` tokens) are ideal for matching specific facts, but can cut off surrounding definitions or caveats. `ParentContextExpander` (`src/ragnarok/context/expansion.py`) restores full context:

1. **Rank-Ordered Deduplication:** Multiple child hits belonging to the same parent section collapse into a single `ExpandedParentContext` keyed by `parent_chunk_id`, keeping the highest rank (`best_child_rank`).
2. **Batched DuckDB Lookup (`get_parent_chunks_by_ids`):** Fetches missing parent texts in one parameterized `ANY(?)` DuckDB query, while warm hits resolve directly from the `4096`-entry thread-safe LRU cache.
3. **Zero Synthetic Rescoring:** Expansion preserves the retrieval/reranker rank order rather than inventing synthetic parent scores.

---

## 3. In-Flight Screening & RAES Governance

### 3.1 In-Flight Context Screening (`ContextSecurityGuard`)
Even if a document bypassed or predated ingestion checks, `ContextSecurityGuard` (`src/ragnarok/guardrails/context_guard.py`) screens every expanded parent passage before it enters the LLM prompt:
- Configured in `config.toml`: `enable_context_screening = true`, `context_screening_action = "drop"` (supports `"drop"`, `"quarantine"`, or `"sanitize"`).
- Uses shared de-obfuscation (`guardrails/normalization.py`) so obfuscated injections are caught cleanly.

### 3.2 `RaesPipeline` Orchestration (`src/ragnarok/raes/orchestrator.py`)
When `raes.enabled = true` (default), `RaesPipeline` evaluates every expanded parent passage across four specialized assessors before final selection:

| Assessor | Focus | Key Signal Families |
|---|---|---|
| **PRA** (`assessors/pra.py`) | Passage Relevance & Utility | Retrieval rank, lexical/dense alignment, query coverage (`P01–P08`). |
| **IRA** (`assessors/ira.py`) | Instruction & Injection Risk | Heuristic + calibrated injection signals (`J01–J10`, code-aware normalization). |
| **InRA** (`assessors/inra.py`) | Integrity & Grounding Risk | Passage integrity, source consistency, provenance quality (`G01–G08`). |
| **CRA** (`assessors/cra.py`) | Contradiction & Conflict Risk | Entity overlap, bidirectional NLI symmetry, temporal-update & scope-attenuation signals (`C01–C09`). |

- **Policy & Graph Optimization:** `SecurityEligibilityPolicy` classifies each item (`ADMITTED`, `REJECTED`, `ESCALATED`, or `NOT_SELECTED`) according to `security_mode` (`normal`, `restricted`, `fail_closed`). `EvidenceGraphBuilder` models cross-passage relationships (`SAME_ORIGIN`, `DERIVED_FROM`, `CONTRADICTS`), and `EvidenceOptimizer` selects the final high-utility, low-risk subset.
- **Safety Gate Defaults:** Neural classifiers `j10.enabled = false` and `c09.enabled = false` (`production_activation_gate_passed = false`) remain intentionally gated in default runtime until out-of-distribution false-positive thresholds are met.
- **Fail-Closed Enforcement:** With `allow_fallback_on_error = false`, any RAES infrastructure or scoring failure raises `RaesUnavailableError` or `RaesFallbackBlockedError` rather than falling back to unscreened context.

---

## 4. Token Budgeting & Provenance Formatting

### 4.1 Whole-Parent Token Budgeting (`TokenBudgetEngine`)
`TokenBudgetEngine` (`src/ragnarok/context/budget.py`) packs expanded parent blocks greedily in descending rank order against `config.context_management.max_tokens` (`4000` tokens by default, overridable via API `budget` up to `32000` or CLI `--budget`):
- Counts tokens using the configured tokenizer (`transformers.AutoTokenizer` with `tiktoken` fallback).
- Stops cleanly before exceeding `max_tokens`, recording `selected_parent_count` and `omitted_parent_count` on `AssembledContextPayload`.

### 4.2 Structured Context & Provenance Map (`ContextFormatter`)
`ContextFormatter` (`src/ragnarok/context/formatter.py`) renders each selected parent into an explicit, LLM-readable block and builds the 1:1 `provenance_map` required for inline citations:

```text
  [Source 1] (File: architecture.md | Section: Storage > DuckDB)
  <Full 2000-token parent passage content>

  [Source 2] (File: security.md | Section: Guardrails)
  <Full 2000-token parent passage content>
```

| Payload Field (`AssembledContextPayload`) | Consumer | Role |
|---|---|---|
| `assembled_context_text` | `UniversalGenerationGateway` / LLM | Grounded context prompt containing `[Source N]` blocks. |
| `context_blocks` | Web UI Evidence Drawer / CLI `/sources` | Metadata (`source_index`, `filename`, `heading_path`, `token_count`, `parent_chunk_id`, `content`). |
| `provenance_map` | `resolve_citations()` | Maps `"[Source N]"` to canonical `document_id`, `parent_chunk_id`, `filename`, and `heading_path`. |
| `gateway_bundle` | `UniversalGenerationGateway` | Carries per-item `admitted`/`selected`/`content_version` flags and in-memory `context_payload` snapshot (`version_snapshot_hash=''` by default in `RaesPipeline`). |
| `raes_telemetry` | API / CLI / Metrics | Exposes RAES mode, gate states (`j10_enabled`, `c09_enabled`), and `snapshot_hash_prefix`. |
