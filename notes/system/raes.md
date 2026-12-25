# RAES-OPT & Universal Generation Gateway (Frozen Research Archive)

RAGnarok preserves the frozen **RAES-OPT** research architecture (`src/ragnarok/raes/`, `evidence/`, `gateway/`) as an untouched research artifact alongside its Fast Mode production pipeline.

> [!NOTE]
> **Production Lock Decision:** In `config.toml`, `raes.locked = true` and `raes.enabled = false`. When `raes.locked = true`, `load_config()` blocks accidental `raes.enabled = true` activation in production so normal RAGnarok runs never trigger heavy neural `RAES-OPT` codepaths.

---

## 1. Operating Mode Boundary

| Mode | `config.toml` | Indexing Backend | Security Enforcement |
|---|---|---|---|
| **Production Mode (Default, Locked)** | `raes.locked = true`, `raes.enabled = false` | `Tantivy + USearch INT8` | **4-Way Guardrails** + SHA-256 provenance receipt (`4-Way Guardrails · SHA-256 Evidence Receipt`). |
| **Frozen Research Mode (Isolated Tests)** | `raes.enabled = true` (in-memory/unlocked) | `legacy` (`BM25s + TurboVec`) | Full `RaesPipeline` (`PRA`, `IRA`, `InRA`, `CRA`) + `EvidenceRegistry` + `UniversalGenerationGateway`. |

---

## 2. RAES-OPT & Gateway Guarantees (Research Archive)

- **Context Pipeline (`src/ragnarok/retrieval/pipeline.py`):** When `raes.enabled = true`, `retrieve_and_assemble_context()` invokes `get_shared_raes_opt_components()` and `build_raes_opt_pipeline()` (`src/ragnarok/raes/raes_opt_config.py`), executing `PRA` (`P09`), `IRA` (`PIGuard`), `InRA`, `CRA` (`DeBERTa NLI`), calibrated risk, `SecurityEligibilityPolicy`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, and `EvidenceRegistry` authorization.
- **Fail-Closed Policy:** When `raes.enabled = true` and `allow_fallback_on_error = false`, assessor or registry failures raise `RaesFallbackBlockedError` / `RaesUnavailableError` without falling back to unscreened retrieval.
- **Universal Generation Gateway (`src/ragnarok/gateway/service.py`):** Validates `admitted && selected && version_valid` against DuckDB `EvidenceRegistry` before releasing sync or streaming LLM responses. (In default `raes.enabled = false` mode, it operates as a lightweight non-RAES pass-through.)
- **Excluded Refinement:** Experimental `RAES-OPT-Code` remains archived and is not merged into production.
