# Generation, Streaming & Citations Subsystem

RAGnarok's **Generation Subsystem** (`src/ragnarok/generation/`) handles instant conversational replies, async LLM streaming via `LiteLLM`, rate-limit & local fallback readiness, inline citation binding, and numeric integrity verification.

---

## 1. Generation & Citation Flow

```mermaid
flowchart TD
    Q["Query"] --> INST{"Instant Reply?<br/>match_instant_reply()"}
    INST -- "Match" --> IR["0ms Predefined Reply<br/>(No Retrieval / No LLM)"]
    INST -- "No Match" --> CTX["Assembled [Source N] Context<br/>+ Session Canary Token"]
    CTX --> LLM["LiteLLM Streaming<br/>(Groq / Gemini / Fallback / Ollama)"]
    LLM --> SAN["SpeculativeStreamSanitizer<br/>• 64-char Sliding Window<br/>• Secret/PII Redaction<br/>• Canary Tripwire Abort"]
    SAN --> CIT["Citation Post-Processing<br/>• normalize_citation_markers()<br/>• strip_ghost_citations()<br/>• compute_citation_coverage()"]
    CIT --> NUM["verify_numeric_citation_integrity()<br/>(Verify numbers/ports/dates vs sources)"]
    NUM --> OUT["Grounded Answer + Provenance Cards<br/>+ 4-Way Guardrails · SHA-256 Receipt"]
```

---

## 2. Key Modules & Features

| Component | Module | Behavior |
|---|---|---|
| **Instant Conversational Replies** | `core/conversational.py` | Handles greetings and identity queries (`Hi`, `Hello`, `Who are you?`) in `0ms` with zero retrieval/LLM tokens; provides a built-in system overview when the corpus is empty. |
| **LLM Streaming & Fallback** | `generation/generator.py`, `fallback.py`, `rate_limiter.py` | Streams via `LiteLLM` with per-provider rate-limit pacing, multi-model fallback chain, and optional local Ollama readiness (`OLLAMA_API_BASE`). |
| **Citation Normalization & Ghost Stripping** | `generation/citations.py` | Expands grouped markers (`[1, 2]`, `[3-4]` → `[1][2]`, `[3][4]`), strips out-of-range ghost citations (`strip_ghost_citations`), computes sentence citation coverage, and resolves `[N]` footnotes. |
| **Streaming Sanitizer & Canary** | `guardrails/output_guard.py` (`SpeculativeStreamSanitizer`) | Holds open secret prefixes (`sk-`, `gsk_`, `AIza`, `Bearer`, `-----BEGIN`) across token boundaries and aborts immediately if the session `CANARY-<hex>` token leaks. |
| **Numeric Integrity & Receipt** | `guardrails/output_guard.py` (`verify_numeric_citation_integrity`, `build_provenance_receipt`) | Deterministically checks numbers, ports, percentages, and versions against cited evidence (`⚠️ Verify numeric claim` if unverified) and attaches a SHA-256 provenance receipt (`4-Way Guardrails · SHA-256 Evidence Receipt`). |
