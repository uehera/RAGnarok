# System Documentation

Technical reference for **RAGnarok**'s local-production subsystems (`DuckDB + Tantivy + USearch INT8 + FlashRank ONNX + 4-Way Guardrails`).

- [Back to Docs Index](../index.md)

- [Architecture](architecture.md) — End-to-end topology, design decisions, modular package map, and `data/` layout.
- [Migrations](migrations.md) — Complete migration, RAES freeze/lock, and verification report (`v1.1-opt` → `v1.2-opt`).
- [Tech Stack](tech_stack.md) — Runtime, storage, indexing, ONNX models, guardrails, web SPA, and tooling stack.
- [API](api.md) — Modular FastAPI sub-routers (`api/routers/`), lifespan sync, auth, and REST/SSE endpoints.
- [Ingestion](ingestion.md) — Multi-format parsing, Document Guard quarantine, and two-stage parent-child chunking.
- [Storage & Indexing](storage_index.md) — Embedded DuckDB, Tantivy, USearch INT8, startup sync, and legacy research parity.
- [Retrieval](retrieval.md) — Query-aware filtering, weighted RRF, Self-RAG, Multi-Hop, and FlashRank ONNX reranking.
- [Context](context.md) — Parent expansion, token budgeting, and `ContextSecurityGuard` surgical line de-fanging.
- [Guardrails](guardrails.md) — 4-Way Defense-in-Depth (`Input`, `Document`, `Context`, `Output`) and SHA-256 provenance receipts.
- [Generation](generation.md) — Instant `0ms` replies, LiteLLM streaming/fallback, canary tripwire, and citation checks.
- [RAES Archive](raes.md) — Frozen `RAES-OPT` & `UniversalGenerationGateway` status and `raes.locked = true` boundary.
