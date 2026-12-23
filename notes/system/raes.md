# RAES-OPT & Universal Generation Gateway

RAGnarok preserves the frozen **RAES-OPT (`8ae98f3`)** research architecture (`src/ragnarok/raes/`, `evidence/`, `gateway/`) alongside its Fast Mode production pipeline.

---

## 1. Operating Mode Boundary

| Mode | `config.toml` | Indexing Backend | Security Enforcement |
|---|---|---|---|
| **Fast Mode (Default)** | `raes.enabled = false` | `Tantivy + USearch INT8` | 4-Way Guardrail Shield + lightweight SHA-256 provenance receipt. |
| **RAES-OPT Mode** | `raes.enabled = true` | `legacy` (`BM25s + TurboVec`) | Full `RaesPipeline` (`PRA`, `IRA`, `InRA`, `CRA`) + `EvidenceRegistry` + `UniversalGenerationGateway`. |

---

## 2. RAES-OPT & Gateway Guarantees (When Enabled)

- **Context Pipeline (`src/ragnarok/retrieval/pipeline.py`):** `retrieve_and_assemble_context()` invokes `get_shared_raes_opt_components()` and `build_raes_opt_pipeline()` (`src/ragnarok/raes/raes_opt_config.py`), executing PRA (P09), IRA (`PIGuard`), InRA, CRA (`DeBERTa NLI` + entity-relation checks), calibrated risk, `SecurityEligibilityPolicy`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, and `EvidenceRegistry` authorization.
- **Fail-Closed Policy:** When `raes.enabled = true` and `allow_fallback_on_error = false`, assessor or registry failures raise `RaesFallbackBlockedError` / `RaesUnavailableError` without falling back to unscreened retrieval.
- **Universal Generation Gateway (`src/ragnarok/gateway/service.py`):** Validates `admitted && selected && version_valid` against DuckDB `EvidenceRegistry` before releasing sync or streaming LLM responses.
- **Frozen Research Identity:** Production `main` preserves the Phase 4–5.5 hardened `RAES-OPT` runtime (`8ae98f3d3108da02c6355729cd6f609ba20600a1`). Experimental `RAES-OPT-Code` (`e6c726080785f2e7dc1e059eeb2b68b23f33bbfb`) is archived and not merged into production.
