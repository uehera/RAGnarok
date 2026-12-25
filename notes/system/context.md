# Context Management & In-Flight Screening

RAGnarok's **Context Management Subsystem** (`src/ragnarok/context/`) expands top child hits into full DuckDB parent passages, packs them within a strict token budget, and screens them via **ContextSecurityGuard** before prompt assembly.

> [!NOTE]
> **RAES Decision:** In default production (`raes.locked = true`, `raes.enabled = false`), context assembly runs **ContextSecurityGuard** (fast deterministic + surgical line de-fanging) rather than frozen `RAES-OPT`'s neural assessors and Evidence Graph optimizer.

---

## 1. Context Assembly Flow

```mermaid
flowchart TD
    C["Top-K ChildResultCandidates"] --> EXP["1. Parent Expansion<br/>DuckDB Lookup + 4096-Entry LRU Cache"]
    EXP --> BDG["2. Smart Token Budgeting<br/>budget_parent_contexts() (max_tokens=4000)"]
    BDG --> GRD["3. ContextSecurityGuard<br/>• DuckDB SHA-256 Clean-Chunk Cache<br/>• Aho-Corasick / Pattern Scan<br/>• Dual-Score Poison Spike Check<br/>• Surgical Line-Level De-Fanging"]
    GRD --> FMT["4. Prompt Formatting<br/>[Source N] Blocks + Provenance Map"]
```

---

## 2. Core Invariants & Optimizations

| Component | Module | Responsibility |
|---|---|---|
| **Parent Expansion** | `expansion.py` | Maps child `parent_chunk_id`s to full `2000`-token parent passages while preserving `best_child_rank` order. |
| **Smart Token Budgeting** | `budget.py` (`budget_parent_contexts`) | Enforces `max_tokens = 4000` with **whole-parent integrity** (never slices parents mid-thought) and relevance-ordered cutoff. |
| **Clean-Chunk Cache** | `guardrails/context_guard.py` | Checks DuckDB `chunk_sha256` clean verdicts so verified chunks skip re-scanning (`0.00 ms`). |
| **Poison Spike Detector** | `guardrails/context_guard.py` | Flags extreme BM25 vs. dense rank divergence paired with imperative verbs for targeted inspection. |
| **Surgical Line De-Fanging** | `guardrails/context_guard.py` (`_surgically_defang_lines`) | Strips only injected lines (`[REDACTED_INSTRUCTION]`) while keeping clean surrounding technical lines (`100.00%` clean-fact retention when clean word threshold is met). |
| **Provenance Formatting** | `formatter.py` | Formats `[Source 1]`, `[Source 2]` blocks and builds the citation metadata map for the UI Evidence drawer and CLI `/sources`. |
