# 4-Way Guardrails & Security Architecture

RAGnarok's **4-Way Guardrail System** (`src/ragnarok/guardrails/`) is the primary security shield in Fast Mode (`raes.enabled = false`), protecting every stage from document upload to streaming token output.

---

## 1. 4-Way Defense Topology

```mermaid
flowchart LR
    U["User Query"] --> G1["1. Input Guard<br>• Tier 1 Regex + De-Obfuscation<br>• Educational Cyber Escalation<br>• Multi-Turn Split-Payload Check<br>• Tier 2 Semantic Guard"]
    D["Uploaded File"] --> G2["2. Document Guard<br>• Pre-Ingestion IPI Scan<br>• Quarantine Isolation (data/quarantine/)"]
    C["Retrieved Parents"] --> G3["3. Context Guard<br>• DuckDB SHA-256 Clean Cache<br>• Dual-Score Poison Spike Check<br>• Surgical Line-Level De-Fanging"]
    L["LLM Token Stream"] --> G4["4. Output Guard<br>• SpeculativeStreamSanitizer<br>• Session Canary Tripwire<br>• Numeric Integrity Check"]
```

---

## 2. Guardrail Layers Explained

| Layer | Module | Key Mechanisms |
|---|---|---|
| **1. Input Guard** | `input_guard.py` | **Tier 1 (`< 1 ms`):** Token/length limits, null/control-char rejection, Unicode/leetspeak/Base64 normalization, and injection regexes.<br>**Precision Upgrade:** `_should_escalate_educational_query()` lets definitional cybersecurity questions (e.g., *"What is prompt injection?"*) pass without false positives, while `_check_multiturn_split_injection()` catches split payloads across turns without false-flagging educational follow-ups.<br>**Tier 2:** Semantic classifier (`deberta` or `litellm`). |
| **2. Document Guard** | `document_guard.py` | Scans parsed documents before chunking/indexing. Malicious files are quarantined to `data/quarantine/` with a JSON forensic report (`0%` DuckDB/Tantivy/USearch contamination). |
| **3. Context Guard** | `context_guard.py` | Checks DuckDB `chunk_sha256` clean-verdict cache (`0.00 ms` repeat checks), flags rank-divergence poison spikes, and uses `_surgically_defang_lines()` to redact only malicious lines while keeping clean technical sentences intact. |
| **4. Output Guard** | `output_guard.py` | `SpeculativeStreamSanitizer` redacts secrets/PII (`OPENAI_KEY`, `GROQ_KEY`, `EMAIL`, `SSN`, etc.) across streaming chunks, triggers `SYSTEM_PROMPT_EXFILTRATION` if a session canary token appears, and runs `verify_numeric_citation_integrity()`. |
