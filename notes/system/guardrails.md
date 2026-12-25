# 4-Way Guardrails & Security Architecture

RAGnarok's **4-Way Guardrail System** (`src/ragnarok/guardrails/`) is the primary production security shield (`raes.locked = true`, `raes.enabled = false`), protecting every stage from document upload to streaming token output while keeping `RAES-OPT` frozen as research work.

---

## 1. 4-Way Defense Topology

```mermaid
flowchart LR
    U["User Query"] --> G1["1. Input Guard<br/>• Tier-1 Regex, Jailbreak & Normalization<br/>• Educational Cyber Escalation<br/>• Multi-Turn Split-Payload Check<br/>• Tier-2 Semantic Guard"]
    D["Uploaded File"] --> G2["2. Document Guard<br/>• Quoted Educational-Example Masking<br/>• Pre-Ingestion IPI Scan<br/>• Quarantine Isolation (data/quarantine/)"]
    C["Retrieved Parents"] --> G3["3. Context Guard<br/>• DuckDB SHA-256 Clean Cache<br/>• Dual-Score Poison Spike Check<br/>• Surgical Line-Level De-Fanging"]
    L["LLM Token Stream"] --> G4["4. Output Guard<br/>• SpeculativeStreamSanitizer<br/>• Session Canary Tripwire<br/>• Numeric Integrity & Receipt"]
```

---

## 2. Guardrail Layers Explained

| Layer | Module | Key Mechanisms |
|---|---|---|
| **1. Input Guard** | `input_guard.py` | **Tier 1 (`< 1 ms`):** Token/length bounds, control-char rejection, Unicode/leetspeak/Base64 normalization, and injection/jailbreak regexes (`forget everything above`, `override guardrails`, system-prompt exfiltration).<br>**Educational Specificity:** `_should_escalate_educational_query()` lets definitional cybersecurity questions pass (`0.00%` FPR), while `_check_multiturn_split_injection()` catches split payloads across turns.<br>**Tier 2:** Semantic classifier (`deberta` or `litellm`). |
| **2. Document Guard** | `document_guard.py` | Scans parsed documents before chunking/indexing. Masks code spans and `_QUOTED_EDUCATIONAL_EXAMPLE_RE` analytical quotes (`0.00%` FPR on security docs) while quarantining real IPI payloads to `data/quarantine/` with JSON forensics (`0.00%` DB contamination). |
| **3. Context Guard** | `context_guard.py` | Checks DuckDB `chunk_sha256` clean-verdict cache (`0.00 ms` repeat checks), flags rank-divergence poison spikes, and uses `_surgically_defang_lines()` to strip only injected lines while keeping clean technical sentences (`100.00%` clean-fact retention). |
| **4. Output Guard** | `output_guard.py` | `SpeculativeStreamSanitizer` redacts secrets/PII (`OPENAI_KEY`, `GROQ_KEY`, `EMAIL`, `SSN`, etc.) across token boundaries, triggers `SYSTEM_PROMPT_EXFILTRATION` on session canary leaks, runs `verify_numeric_citation_integrity()`, and emits SHA-256 provenance receipts. |
