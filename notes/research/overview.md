# RAGnarok Research Overview & Scope Boundaries

RAGnarok investigates security-aware evidence admission, conflict preservation, and verified response release for retrieval-augmented generation (**RAES / RAES-OPT**).

---

## 1. Repository Scope Boundaries

| Scope | Repository | What Lives Here |
|---|---|---|
| **Local-Production RAG System** | `RAGnarok` *(this repository)* | CPU-first production pipeline (`DuckDB` + `Tantivy` + `USearch INT8`), 4-Way Guardrails, `rag ui` / `rag chat` / `rag dev`, and preserved `RAES-OPT` modules. |
| **Research Artifacts & Benchmarks** | `RAGnarok-Research` *(private)* | Experimental protocols, ablation runners, numerical findings, claim-evidence matrices, and frozen evaluation datasets (released per publication policy). |

- **Manuscript Reference:** *RAES: Security-Aware Context Screening and Evidence Selection for Retrieval-Augmented Generation* — Dr. Mallikarjuna S. B, Swayam R. Vernekar, Prajwal M, Sampatkumar H. Angadi, Vishwanath M. M.
- **Research Freeze (20 December 2026):** Sets 1–4 (`900` cumulative case instances, `5,225` cumulative logical outcomes) are permanently frozen in `RAGnarok-Research`. Frozen `RAES-OPT` (`8ae98f3`) is retained as the authoritative research candidate; experimental `RAES-OPT-Code` (`e6c7260`) is archived (not merged into production) after failing Set 4 screening-level security acceptance criteria.

---

## 2. Architectural Decision: Fast Mode vs. RAES-OPT

To balance **interactive CPU speed** with **research integrity**, RAGnarok cleanly separates its default production path from the frozen RAES research core:

1. **Default Production Mode (`raes.enabled = false` — Fast Mode):**
   - **Primary Security Shield:** The **4-Way Guardrail System** (Input Guard with educational-query escalation & multi-turn split detection, Document Guard + Quarantine, Context Guard with Aho-Corasick + DuckDB SHA-256 clean-chunk cache + surgical line de-fanging, and Output Guard with streaming canary tripwire & numeric citation integrity).
   - **Indexing & Retrieval:** Incremental **Tantivy** (BM25) + **USearch INT8** (HNSW) + weighted RRF + FlashRank reranking for fast local CPU responses.
2. **Research / High-Assurance Mode (`raes.enabled = true` — Frozen `RAES-OPT`):**
   - Preserves the frozen `RAES-OPT` (`8ae98f3`) evidence-selection pipeline (`PRA`, `IRA`, `InRA`, `CRA`, `EvidenceGraphBuilder`, `EvidenceOptimizer`, `EvidenceRegistry`, and `UniversalGenerationGateway`).
   - Disabled by default on CPU to avoid multi-model NLI/scoring latency overhead on normal queries, and intended for GPU-accelerated or high-assurance research evaluation. When enabled, RAGnarok automatically routes indexing/retrieval to the `legacy` (`BM25s + TurboVec`) path to preserve exact research parity.
