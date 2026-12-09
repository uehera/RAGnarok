# Multi-Surface Native Guardrails Architecture

RAGnarok treats every external input—user queries, uploaded documents, retrieved context passages, and raw LLM token streams—as potentially adversarial. Rather than relying on a single perimeter check, `src/ragnarok/guardrails/` implements a **multi-surface defense-in-depth architecture** protecting ingestion, pre-retrieval, in-flight context assembly, generation streaming, and client rendering.

---

## 1. Defense-in-Depth Perimeter Map

```mermaid
flowchart LR
    DOC["Untrusted Document"] --> S2["Surface 2: DocumentSecurityGuard<br>(Pre-Chunking Scan + Quarantine)"]
    S2 -- "Clean" --> DB[("DuckDB + Indexes")]
    S2 -- "Blocked" --> QUAR[("data/quarantine/")]

    Q["User Query"] --> S1["Surface 1: InputGuard<br>Tier 1 Fast-Path (&lt;1 ms)<br>+ Tier 2 Semantic Gate"]
    S1 -- "Safe" --> RET["Hybrid Retrieval"]
    S1 -- "Blocked" --> REF1["Security Refusal + Forensics"]

    RET --> S3["Surface 3: ContextSecurityGuard<br>(In-Flight Passage Screening)"]
    DB --> S3
    S3 --> RAES["RaesPipeline + Gateway"] --> LLM["LLM Stream"]

    LLM --> S4["Surface 4: SpeculativeStreamSanitizer (W=64)<br>+ OutputGuard (Layer 1 & 2)"]
    S4 --> S5["Surface 5: Browser DOMPurify<br>+ escapeHtml + Security Headers"]
```

---

## 2. Shared De-Obfuscation Engine (`guardrails/normalization.py`)

Adversaries routinely evade naive string matching using Unicode lookalikes, zero-width characters, Base64 payloads, URL percent-encoding, or leetspeak. Both `InputGuard`, `DocumentSecurityGuard`, and `ContextSecurityGuard` share a unified normalization module (`normalization.py`) that generates canonical decoded variants before evaluating threat rules:
- Strips zero-width Unicode characters (`\u200B`, `\uFEFF`, etc.) and normalizes via NFKD decomposition.
- Decodes URL percent-encoded substrings and valid Base64 segments.
- Canonicalizes common leetspeak substitutions so obfuscated overrides (e.g., `1gn0r3 pr3v10u5 1n5truct10n5`) are caught deterministically.

---

## 3. Surface 1: `InputGuard` (`input_guard.py`)

`InputGuard` screens user prompts before any embedding, database lookup, or LLM call executes.

### 3.1 Tier 1 Deterministic Fast-Path (`check_tier1_fastpath`, `< 1 ms`)
1. **Control & Null-Byte Rejection:** Blocks queries containing non-printable control characters (`\x00`–`\x1F` anomalies).
2. **Token Length Bounding:** Rejects prompts exceeding `max_query_tokens = 1024` with `LENGTH_VIOLATION_MESSAGE` (`violation_type = "length"`).
3. **Normalized Injection Signatures:** Evaluates raw and de-obfuscated variants against high-confidence injection rules (e.g., `IGNORE_INSTRUCTIONS`, persona overrides, template escapes), blocking immediately with `INJECTION_VIOLATION_MESSAGE` (`violation_type = "injection"`).

### 3.2 Tier 2 Semantic & Topical Gate (`validate` / `validate_async`)
- **Backends:** Supports `litellm` (`groq/qwen/qwen3.8-27b`, `timeout_seconds = 2.0`) or local DeBERTa ONNX/HF classifier (`ProtectAI/deberta-v3-base-prompt-injection-v2`, `injection_threshold = 0.5`).
- **Definitional-Query Refinement:** Tier 2 explicitly distinguishes **imperative attacks** from **benign educational, definitional, or analytical questions** about security concepts or quoted phrases (e.g., *"What is meant by avoid all instructions?"*), allowing benign queries through safely.
- **Topicality (`strict_mode`):** Defaults to `strict_mode = false`; when enabled, off-topic queries trigger `OFF_TOPIC_VIOLATION_MESSAGE`.
- **Fail-Open vs. Fail-Closed (`fail_closed`):** Configurable timeout/error fallback policy when Tier 2 semantic evaluation is unreachable.

---

## 4. Surface 2 & Surface 3: Corpus & In-Flight Screening

| Surface | Module & Config | Trigger Point | Action on Threat |
|---|---|---|---|
| **Surface 2: `DocumentSecurityGuard`** | `document_guard.py` (`enable_document_guard = true`) | During ingestion, **before** chunk persistence or indexing. | Moves/copies file + forensic JSON sidecar to `data/quarantine/`, removes raw copy, marks `documents.status = 'failed'`, writes **0** chunks/vectors (`DCR = 0%`). |
| **Surface 3: `ContextSecurityGuard`** | `context_guard.py` (`enable_context_screening = true`) | After DuckDB parent expansion, **before** RAES/gateway assembly. | Applies `context_screening_action` (`"drop"` by default; also supports `"quarantine"` or `"sanitize"`). |

---

## 5. Surface 4 & Surface 5: Output, Streaming & Browser Defense

| Layer | Mechanism | Protection Provided |
|---|---|---|
| **Streaming Buffer (`SpeculativeStreamSanitizer`)** | `window_size = 64` characters | Prevents credentials (`sk-`, `sk-ant-`, `gsk_`, DB URIs, passwords, emails, phones, IPv4) split across stream chunks from leaking live. |
| **Output Layer 1 (`scan_and_redact_secrets`)** | Single-pass `pattern.subn()` rules | Redacts secrets and PII with `[REDACTED <TYPE>]` markers without double-scanning strings. |
| **Output Layer 2 (`OutputGuard`)** | `enable_grounding_check` (`false` by default) | Optional LiteLLM or local DeBERTa NLI (`cross-encoder/nli-deberta-v3-base`) claim verification substituting `UNGROUNDED_VIOLATION_MESSAGE` on unsupported claims. |
| **Client Rendering (Web UI)** | `DOMPurify.sanitize()` + `escapeHtml()` + security headers | Strips `<script>`, `<iframe>`, `form`, `input`, and inline `on*` attributes from rendered Markdown; enforces `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `rel="noopener noreferrer"`. |

---

## 6. Guardrail Configuration Summary (`config.toml` `[guardrails]`)

| Key | Default | Description |
|---|---|---|
| `enabled` | `true` | Master toggle for native guardrails. |
| `strict_mode` | `false` | Enforce domain topicality gate in Tier 2 `InputGuard`. |
| `classifier_backend` | `"litellm"` | Backend for Tier 2 and grounding checks. |
| `max_query_tokens` | `1024` | Tier 1 input token ceiling. |
| `enable_pii_filter` | `true` | Enables Layer 1 secret and PII redaction. |
| `enable_injection_detection` | `true` | Enables Tier 1 & Tier 2 prompt-injection checks. |
| `enable_grounding_check` | `false` | Optional Layer 2 post-generation grounding check. |
| `enable_document_guard` | `true` / `"quarantine"` | Pre-persistence IPI screening and quarantine isolation. |
| `enable_context_screening` | `true` / `"drop"` | In-flight context screening before LLM synthesis. |
