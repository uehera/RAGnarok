# RAG Chat Interactive Shell (`rag chat`)

**RAG Chat** (`src/ragnarok/cli/repl.py`, `ReplSession`) is RAGnarok's interactive, multi-turn conversational terminal shell. It pairs live streaming synthesis with session-level retrieval controls, persistent command history, inline source inspection, and full **RAES + Guardrails** enforcement.

For document ingestion, index rebuilds, diagnostics, or component probes, use **RAG Dev** (`uv run rag dev`) instead.

---

## 1. Launching RAG Chat

All four commands below start the identical interactive `chat >` session:

```bash
uv run rag chat
uv run rag c
uv run rag -c
uv run rag --chat
```

*(You can also transition directly into RAG Chat from inside **RAG Dev** by typing `chat` or `/chat`.)*

### Interactive Shell Features
- **Persistent History:** Saves session input history to `~/.ragnarok_history` via `prompt_toolkit.history.FileHistory`.
- **Tab Completion:** Autocompletes all slash commands (`/sources`, `/source`, `/strategy`, `/rerank`, `/multihop`, `/status`, `/clear`, `/exit`, `/quit`, `/help`).
- **Quiet Logging:** Automatically suppresses noisy background structlog chatter (`configure_chat_logging(quiet=True)`) so streamed answers and citations stay clean.

---

## 2. Slash Commands & Session Controls

| Command | Arguments | Behavior |
|---|---|---|
| `/help` | — | Displays the RAG Chat command reference table. |
| `/sources` | — | Lists all retrieved `[Source N]` parent blocks from the most recent query (filename, section heading, token count, and rank). |
| `/source <N>` (or `/s <N>`) | `<N>` (integer) | Displays the **full untruncated text**, section path, token count, and `Parent UUID` of source block `[N]` in a Rich panel. Without `<N>`, displays the sources table. |
| `/strategy <mode>` | `lexical \| dense \| hybrid` | Switches the retrieval modality for subsequent turns (default: `hybrid`). |
| `/rerank <state>` | `on \| off` | Toggles FlashRank Cross-Encoder reranking (default: `on`). |
| `/multihop <state>` | `on \| off` | Toggles two-hop clause & entity-bridge retrieval (default: `off`). |
| `/status` | — | Displays active strategy/rerank/multihop toggles, turn count, and live RAES governance gates (`j10.enabled`, `c09.enabled`, `allow_fallback_on_error`, `grounding_check`). |
| `/clear` | — | Resets conversation memory (`history`), turn counter, cached sources, and latencies. |
| `/exit`, `/quit`, `:q` | — | Cleanly exits the RAG Chat session. |

---

## 3. Multi-Turn Retrieval & Safety Pipeline

Every natural-language prompt entered at `chat >` flows through five stages:

1. **Pre-Retrieval Input Guard (`InputGuard`):** Screens the query before retrieval. If an injection or control-byte violation is detected, RAG Chat displays a **Security Firewall · Threat Intercepted** banner with the refusal forensics and returns to the prompt without querying DuckDB or calling an LLM.
2. **Conversational Follow-Up Augmentation (`_derive_retrieval_query`):** When `history` is non-empty and your prompt is a short follow-up (`<= 5` words) or uses referential/follow-up terms (`it`, `they`, `compare`, `summarize`, `why`, `how`, `details`, `expand`, `both`, etc.), RAG Chat automatically augments the retrieval query with your previous question so follow-ups retrieve relevant context.
3. **Retrieval, RAES & Snapshot Verification:** Runs `retrieve_and_assemble_context()` using your active `/strategy`, `/rerank`, and `/multihop` settings, validates the `GatewayEvidenceBundle` against DuckDB `EvidenceRegistry`, and caches `last_context_payload` for `/sources` and `/source <N>`.
4. **Live Streaming via `UniversalGenerationGateway`:** Streams tokens live to the terminal through `SpeculativeStreamSanitizer` (`64`-char sliding window), redacting any secrets or PII before they print.
5. **Post-Turn Guardrails & Memory Hygiene:**
   - Displays an **Output Guard** notice if sensitive tokens were redacted (`[REDACTED <TYPE>]`).
   - Displays a **Grounding Warning** if an answer is flagged ungrounded—and stores `[Ungrounded response flagged by Output Guard]` instead of the ungrounded text in `history` so unverified claims do not contaminate later turns.

---

## 4. Example Interactive Session

```text
chat > /status
  Retrieval Strategy     hybrid
  Cross-Encoder Rerank   on
  Multi-Hop Bridge       off
  RAES Governance        enabled=True · mode=normal · fallback=False
  Classifier Gates       j10.enabled=False · c09.enabled=False · grounding_check=False
  Session Turns          0

chat > /multihop on
✓ Multi-hop bridge retrieval enabled

chat > Which engineer led Project Atlas before the Q4 audit?
RAGnarok (strategy=hybrid, rerank=on, multihop=on, raes=on)
...streamed grounded answer with [1], [2] citations...

chat > /source 1
╭─ Source [1]: atlas_leadership.md ─────────────────────────────────────────────╮
│ <Full parent chunk text and provenance metadata>                              │
╰───────────────────────────────────────────────────────────────────────────────╯

chat > Summarize the timeline
...automatically augments retrieval with previous turn context...

chat > /clear
✓ Conversation history and turn memory cleared

chat > :q
Ending session...
```

---

## 5. Offline & Provider Troubleshooting in Chat

- **Provider Unreachable / Missing API Key:** If retrieval succeeds but the LLM provider is unreachable (e.g., offline mode or missing `GROQ_API_KEY`), RAG Chat prints a **Provider Notice** showing how many source candidates were retrieved and reminds you that you can still inspect the retrieved passages immediately using `/sources` and `/source <N>`.
- **Empty Corpus / Database Errors:** Run `uv run rag doctor` and `uv run rag stats` in your terminal to confirm documents are ingested and indexes are ready.
