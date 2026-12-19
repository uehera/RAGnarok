# RAGnarok

**Document-grounded Retrieval-Augmented Generation with evidence integrity, verification gateway, and output guardrails.**

## Overview
RAGnarok is a local-first, security-hardened Retrieval-Augmented Generation (RAG) system combining hybrid lexical + dense retrieval, cross-encoder reranking, Risk-Aware Evidence Selection (RAES), query-bound `EvidenceRegistry` authorization, and buffered `OutputGuard` grounding/PII verification.

## Key Capabilities
- **Ingestion & Chunking:** PDF/Markdown/text parsing via `PyMuPDF4LLM`, SHA-256 deduplication, DuckDB parent-child storage.
- **Hybrid Retrieval:** `bm25s` lexical search + `FastEmbed` (`BAAI/bge-small-en-v1.5`) `TurboVec` dense search with RRF ($k=60$) and `FlashRank` (`ms-marco-MiniLM-L-12-v2`) reranking.
- **RAES Security Screening & Selection:** Provenance (PRA), instruction-risk (IRA), integrity (InRA), and conflict-risk (CRA) assessors, calibrated risk eligibility, claim-aware evidence graph, and conflict-preserving token-budgeted selection.
- **Universal Generation Gateway & OutputGuard:** Pre-generation `EvidenceRegistry` + snapshot-hash enforcement and post-generation NLI grounding + PII/secret redaction.
- **Interfaces:** FastAPI SSE gateway (`rag serve`), viewport-locked Web UI (`rag ui`), and `Typer` + `Rich` CLI/REPL (`rag <command>`).

## Quick Start
```bash
uv sync
RAGNAROK_FORBID_PROD_DB=1 uv run pytest tests/raes/
```

Configure runtime settings in `config.toml` and provider secrets in `.env` (see [Developer Setup](notes/developer/setup.md) and [CLI Reference](notes/developer/cli.md)).

## Documentation (`notes/`)
- [Documentation Index](notes/index.md)
- [System Architecture](notes/system/architecture.md)
- [RAES & Security Gateway](notes/system/raes.md)
- [Developer Guides](notes/developer/index.md)
- [Research Overview](notes/research/overview.md)

## Research & Release Status
- **Production Branch (`main`):** Production integration of the frozen RAES-OPT architecture (`v1.0.0` baseline + Phase 5.5 hardening). Note: `v1.1.opt` is not released; experimental `RAES-OPT-Code` (`e6c7260`) is archived and **not** merged into production.
- **Private Research Repository (`RAGnarok-Research`):** Holds frozen Sets 1–4 experimental evidence (`900` case instances, `5,225` logical outcomes, permanently frozen 20 December 2026), reproducibility scripts, and manuscript inputs.

## License
See [LICENSE](LICENSE).
