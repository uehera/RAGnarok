# RAGnarok Web UI Guide (`rag ui`)

The **RAGnarok Web Interface** is an air-gapped, single-page application served directly by FastAPI (`src/ragnarok/api/static/`). All rendering libraries (`DOMPurify`, `Marked`, `Highlight.js`, `KaTeX` + local `.woff2` fonts, and `Chart.js`) are bundled locally under `static/vendor/` so the interface works completely offline without external CDN requests.

---

## 1. Launching the Web UI

```bash
# Default local launch (http://127.0.0.1:8000)
uv run rag ui

# Alias and custom host/port options
uv run rag serve --host 127.0.0.1 --port 8080 --reload
```

> **Note:** DuckDB uses a single-writer file lock on `data/db/ragnarok.duckdb`. When `rag ui` is running, upload and reindex documents directly through the **Library** tab rather than running concurrent CLI write commands (`rag ingest`, `rag reindex`) in another terminal.

---

## 2. Workspace Layout & Navigation

The UI uses a clean three-column shell:
1. **Left Navigation & Settings Sidebar:** Switches between **CHAT**, **LIBRARY**, **VAULT**, and **METRICS**, configures retrieval controls (`Strategy`: `Hybrid` / `Vector` / `BM25`, `Reranking`, `Self-RAG Gate`, `Multi-Hop Synthesis`), and provides the **EXIT** confirmation control.
2. **Center Workspace:** Displays the active view (`#chatView`, `#libraryView`, `#vaultView`, or `#metricsView`).
3. **Right Evidence Panel (`#sidebarEvidence`):** Collapsible focus-mode drawer displaying verified `[Source N]` evidence cards, RAES telemetry/verification badges, and live **RETRIEVAL METRICS** (`Latency`, `Strategy`, `Chunks`).

### Top Header Controls
- **Online Status & Engine Badge:** Confirms live API connectivity and active stack (`DuckDB · BM25s · TurboVec · RAES`).
- **Shortcuts (`?`):** Opens the keyboard shortcuts cheat sheet (`Ctrl+K` focus input, `Enter` submit, `Shift+Enter` newline, `Esc` close modals/drawers, `?` toggle shortcuts).
- **API `/docs`:** Opens interactive OpenAPI Swagger documentation in a hardened tab (`rel="noopener noreferrer"`).

---

## 3. Tab-by-Tab Walkthrough

### 3.1 Chat & Evidence Workspace (`CHAT`)

![RAGnarok Chat Interface](../artifacts/chat_interface.png)

- **Starter Prompts & Multi-Turn Input:** Clickable starter chips populate common queries, or type into the auto-expanding prompt bar (`Enter` to send, `Shift+Enter` for newline).
- **Inline Document Upload (`+` Button):** Upload `.md`, `.txt`, or `.pdf` files (`50 MiB` cap) directly from the chat bar; RAGnarok ingests, screens, and incrementally indexes them in one step.
- **Real-Time SSE Streaming:** Streams answers token-by-token via `POST /api/chat/stream`, rendering Markdown, syntax-highlighted code blocks (with copy buttons), and KaTeX math sanitized through `DOMPurify`.
- **Interactive Citations & Evidence Drawer:** Clicking any inline `[1]`, `[2]` badge highlights the matching card in the **Evidence** panel and opens the **Parent Context Source** modal with query-keyword highlighting.

---

### 3.2 Document Library (`LIBRARY`)

![RAGnarok Library Tab](../artifacts/library.png)

- **Sortable Document Table:** Lists every document stored in DuckDB (`Filename`, `Type`, `Size`, `Chunk Count`, and `Status`).
- **Upload & Batch Ingestion:** Drag-and-drop or browse files to trigger `POST /api/ingest` / `POST /api/ingest/batch` with real-time quarantine/duplicate/success feedback.
- **Manual Reindex:** Triggers `POST /api/reindex` to rebuild BM25s and TurboVec indexes from DuckDB.

---

### 3.3 Quarantine & Forensics Vault (`VAULT`)

![RAGnarok Vault Tab](../artifacts/vault.png)

- **Adversarial Isolation View:** Queries `GET /api/quarantine` to display documents intercepted by `DocumentSecurityGuard` before entering DuckDB (`data/quarantine/`).
- **Forensic Audit Drawer:** Clicking **Inspect Audit** on any quarantined entry opens a structured breakdown of matched threat rules (`threat_tags`), timestamps, and toggleable raw JSON audit metadata.

---

### 3.4 Enterprise Metrics & Verification Dashboard (`METRICS`)

![RAGnarok Metrics Dashboard](../artifacts/metrics.png)

The **Metrics** tab reads live payloads from `GET /api/benchmarks` and presents 4 KPI summary cards across 4 segmented sub-tabs (`12` interactive Chart.js visualizations + verification tables), plus a one-click Markdown report download (`GET /api/benchmarks/report`):

1. **Retrieval & Multi-Hop:** Recall@K convergence (`K=1..20`), cross-domain IR (`SciFact` & `NFCorpus`), and MultiHop-RAG (`609` articles) coverage.
2. **Security & RAES:** BIPIA database contamination defense (`0%` DCR), `InputGuard` / `OutputGuard` enforcement, and Stage 3 classifier gate status (`j10.enabled=False`, `c09.enabled=False`).
3. **Performance & Latency:** Historical Phase 6.5 CPU speedups (`4.19x` DuckDB, `3.97x` FlashRank — **Notes-only**, raw timing artifact unlocated) and latency percentile curves.
4. **Verification Matrix:** Master scorecard across all 5 evaluation layers.

---

## 4. Security & Guardrail Behavior in the UI

![RAGnarok Security Interception](../artifacts/security.png)

When an adversarial prompt injection or policy violation is submitted in **Chat**:
- **Pre-Retrieval Interception:** `InputGuard` blocks the request before retrieval or LLM synthesis runs, returning a structured **Security Refusal** card (`threat_rule`, `tier`, `severity`, `incident_id`, and `latency_ms`) instead of leaking system context.
- **Benign Definitional Queries:** Educational or definitional questions about security terminology pass Tier 2 refinement cleanly while actual imperative overrides are blocked.
- **Client & HTTP Hardening:** Rendered answers pass through `DOMPurify.sanitize()` and `escapeHtml()`, inline `onclick` handlers are absent, and FastAPI enforces `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: strict-origin-when-cross-origin`.
