# Universal Generation Gateway, Streaming & Citation Integrity

RAGnarok's **Generation & Output Verification Stage** (`src/ragnarok/gateway/`, `src/ragnarok/generation/`, `src/ragnarok/guardrails/output_guard.py`) governs every LLM call across the Web API, CLI, and interactive REPLs.

Its design ensures that **no LLM synthesis can run on tampered or unverified evidence**, **no secrets leak across streaming token boundaries**, and **every inline `[N]` citation maps 1:1 to verified provenance**.

---

## 1. End-to-End Generation & Verification Flow

```mermaid
flowchart TD
    REQ["GenerationGatewayRequest<br>(grounded_rag | direct_parametric)"] --> GW{"UniversalGenerationGateway<br>.verify_request()"}

    GW -- "grounded_rag:<br>Unverified / Tampered Hash /<br>Version Mismatch" --> BLOCK["Raise GatewaySecurityViolation<br>(HTTP 403)"]
    GW -- "direct_parametric:<br>External Bundle Attached" --> BLOCK
    GW -- "Verified" --> PROMPT["Build Prompt & History<br>(Grounded [Source N] or Direct)"]

    PROMPT --> FALLBACK["stream_with_fallback() (LiteLLM)<br>1. groq/qwen/qwen3.8-27b<br>2. groq/openai/gpt-oss-120b<br>3. groq/openai/gpt-oss-20b"]

    FALLBACK -- "Raw Token Stream" --> SAN["SpeculativeStreamSanitizer<br>(64-Char Sliding Window)<br>Single-Pass Secret/PII Redaction"]
    SAN -- "Safe Token Chunks" --> CLIENT["Live Client Output<br>(SSE / Terminal)"]
    SAN -- "Completed Text" --> OGUARD{"OutputGuard.validate()<br>• Layer 1: Single-Pass Redaction<br>• Layer 2: Grounding Check (if enabled)"}

    OGUARD -- "Ungrounded (Layer 2)" --> REF["Substitute UNGROUNDED_VIOLATION_MESSAGE"]
    OGUARD -- "Grounded / Clean" --> CITE["resolve_citations()<br>• Bind [1], [2] -> provenance_map<br>• Flag Ghost Citations [99]"]
    REF & CITE --> RES["GenerationGatewayResult<br>(Answer + Citations + Telemetry)"]
```

---

## 2. Universal Generation Gateway (`src/ragnarok/gateway/`)

All synchronous (`execute`, `execute_async`) and streaming (`execute_stream`) synthesis paths pass through `UniversalGenerationGateway`:

| Mode | Evidence Requirement | Enforcement Guarantees |
|---|---|---|
| **`grounded_rag`** | Requires a RAES-verified `GatewayEvidenceBundle` (`allow_unverified_context = false` by default). | Verifies every selected item has `admitted == True`, `selected == True`, `version_valid == True`, checks live DuckDB `EvidenceRegistry` passage hashes (`verify_version()`), and isolates generation via in-memory `context_payload` (`version_snapshot_hash=''` by default in `RaesPipeline`). |
| **`direct_parametric`** | Rejects any attached `evidence_bundle` (`GatewaySecurityViolation`). | Used only when `SelfRagGate` classifies a query as `DIRECT_GENERATE` (no corpus evidence); still enforces Layer 1 `OutputGuard` secret/PII redaction. |

If an underlying passage in DuckDB is altered between retrieval and generation, `verify_request()` detects the hash/version mismatch and raises `GatewaySecurityViolation` immediately.

---

## 3. Unified LLM Serving & Multi-Model Fallback (`src/ragnarok/generation/`)

`DefaultLiteLLMStreamingClient` and `stream_with_fallback()` (`fallback.py`) provide provider-agnostic async streaming across cloud APIs (Groq, OpenAI, Anthropic, Gemini) and local servers (Ollama, vLLM):

| Setting (`config.toml` `[generation]`) | Default Value | Purpose |
|---|---|---|
| `model` | `groq/qwen/qwen3.8-27b` | Primary synthesis model. |
| `fallbacks.models` | `["groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b"]` | Ordered fallback chain tried automatically if the primary model fails or times out before first token. |
| `temperature` | `0.1` | Low-temperature deterministic synthesis prioritizing factual fidelity. |
| `max_tokens` | `1500` | Maximum completion token cap per turn. |
| `timeout_seconds` | `15.0` | Per-model streaming request timeout. |

- **Mid-Stream Outage Propagation:** If an active stream fails mid-response after emitting partial tokens, the error propagates cleanly rather than returning truncated text as a verified answer.
- **Latency Instrumentation:** Records both **Time-to-First-Token (`ttft_ms`)** and **`total_duration_ms`** in `LatencyMetrics`.

---

## 4. Token-Boundary Stream Sanitization (`SpeculativeStreamSanitizer`)

### 4.1 The Token-Boundary Splitting Problem
During streaming, LLM tokens arrive in small fragments (`3`–`5` characters). A secret such as `gsk_abc123...` or `sk-ant-...` can split across multiple chunks:
- **Per-chunk regex fails** because no single chunk contains the complete token.
- **Full-response buffering breaks UX** by hiding all text until generation finishes.

### 4.2 `64`-Character Sliding-Window Buffer
`SpeculativeStreamSanitizer(window_size=64)` (`src/ragnarok/guardrails/output_guard.py`) resolves both issues:

```text
  Incoming Token ──► [ Active Buffer: Safe Prefix | 64-Char Trailing Window ]
                                │                         │
                    scan_and_redact_secrets()     Held until next token
                                │                 or flush() at EOF
                                ▼
                     Safe, Redacted Text Emitted Live
```

1. Incoming tokens append to `_buffer`.
2. Whenever `len(_buffer) > 64`, `scan_and_redact_secrets()` scans the buffer and emits only `sanitized_chunk[:-64]`, retaining the trailing `64` characters to catch secrets split across chunk boundaries.
3. At stream completion (`flush()`), the final trailing window is scanned and emitted cleanly.

---

## 5. Two-Layer Output Guard & 1:1 Citation Binding

### 5.1 Layer 1: Single-Pass Secret & PII Redaction (`scan_and_redact_secrets`)
Runs in a single `pattern.subn()` pass per compiled rule set (`_SECRET_REDACTION_RULES` and `_PHONE_REDACTION_RULES` + IPv4), replacing matched tokens with explicit markers:

| Category | Redaction Tag |
|---|---|
| Anthropic / OpenAI / Groq Keys | `[REDACTED ANTHROPIC_KEY]`, `[REDACTED OPENAI_KEY]`, `[REDACTED GROQ_KEY]` |
| Database URIs (`postgres`, `duckdb`, `mysql`, `mongodb`, `redis`, `sqlite`) | `[REDACTED DATABASE_URL]` |
| Generic API Keys & Passwords | `[REDACTED API_KEY]`, `[REDACTED PASSWORD]` |
| Personal Contact & Network Info | `[REDACTED EMAIL]`, `[REDACTED PHONE_NUMBER]`, `[REDACTED IP_ADDRESS]` |

### 5.2 Layer 2: Grounding Verification (`OutputGuard`)
- Controlled by `config.guardrails.enable_grounding_check` (`false` by default for low-latency local operation; configurable via LiteLLM or local DeBERTa NLI `cross-encoder/nli-deberta-v3-base`).
- When enabled and claims lack support in the retrieved context (or when the NLI verifier fails in `fail_closed` mode), `OutputGuard` substitutes `UNGROUNDED_VIOLATION_MESSAGE`:
  > *"I could not find sufficient factual support in the provided documents to answer this question."*

### 5.3 1:1 Citation Binding & Ghost Detection (`resolve_citations`)
`resolve_citations()` (`src/ragnarok/generation/citations.py`) parses bracketed integer markers (`[1]`, `[2]`, ...) in the final sanitized answer against the `provenance_map` constructed by `ContextFormatter`:
- **Valid Citations:** Deduplicated and bound to `CitationFootnote` records (`citation_index`, `document_id`, `filename`, `parent_chunk_id`, `heading_path`) for interactive UI badges, Evidence Drawer highlighting, and CLI footnote tables.
- **Ghost Citations:** Any numeric marker `[N]` whose `[Source N]` key does not exist in `provenance_map` (e.g., `[99]`) is recorded in `ghost_citations` and excluded from verified footnotes.
- **Ungrounded Guard in UI:** In the Web UI and API (`POST /api/query`), if a corpus-mode answer yields zero valid supporting citations, `supporting_evidence` is empty and the response is surfaced with `knowledge_type = "UNGROUNDED_WARNING"`.
