# RAGnarok Developer Documentation Index

Practical setup, operational, interactive shell, testing, and experimentation guides for working with **RAGnarok** locally.

---

## 1. Documentation Map

| Order | Document | Scope | Key Topics Covered |
| :---: |---|---|---|
| **01** | [`setup.md`](./setup.md) | Installation & Verification | Prerequisites (`Python 3.12`, `uv`), Linux/WSL2 & Windows Git Bash setup, `.env` & `config.toml`, DuckDB initialization, `rag doctor` / `pytest` checks |
| **02** | [`cli.md`](./cli.md) | Terminal CLI (`uv run rag`) | All top-level commands & aliases, independent `rag query` examples, ingestion/reindexing, diagnostics, and 13 `rag test` probes |
| **03** | [`rag_chat.md`](./rag_chat.md) | Conversational REPL (`rag -c`) | Multi-turn `chat >` shell, slash commands (`/sources`, `/source <N>`, `/strategy`, `/rerank`, `/multihop`, `/status`, `/clear`, `:q`), history & completion |
| **04** | [`rag_dev.md`](./rag_dev.md) | Developer Workspace (`rag dev`) | Interactive `rag-dev >` shell combining corpus operations, diagnostics, parameterized `query`, `/source <N>`, probes, and test/eval triggers |
| **05** | [`rag_ui.md`](./rag_ui.md) | Web Interface (`rag ui`) | Air-gapped FastAPI SPA, **Chat** + **Evidence** drawer, **Library**, **Vault** quarantine forensics, **Metrics** dashboard, and UI screenshots |
| **06** | [`testing.md`](./testing.md) | Test Framework (`487` Collected / `406` CI) | `unit/`, `integration/`, `raes/`, `phases/`, `evals/`, `battle/` breakdown, pytest markers, `RAGNAROK_FORBID_PROD_DB=1` isolation, `P4.6` CI (`406` passed excl. evals) |
| **07** | [`experimentations.md`](./experimentations.md) | Hands-On Playbook | Reproducible CLI, RAG Chat, RAG Dev, and Web UI prompts across `corpora/clean/`, `corpora/multihop_demo/`, and `corpora/adversarial/` |

---

## 2. Developer Workflow Navigation

```text
  [ First-Time Setup ]
     └── setup.md ──► uv sync -> .env -> rag doctor -> rag ingest -> pytest -m pipeline_health

  [ Daily Operations & Interfaces ]
     ├── cli.md       (One-off terminal queries, ingestion, reindex & component probes)
     ├── rag_chat.md  (Interactive multi-turn Q&A with /source <N> & /multihop)
     ├── rag_dev.md   (All-in-one developer workspace shell)
     └── rag_ui.md    (Browser SPA: Chat, Library, Vault & 12-chart Metrics)

  [ Verification & Hands-On Experiments ]
     ├── testing.md          (487 collected pytest cases; P4.6 CI 406 passed excl. evals)
     └── experimentations.md (Curated queries, adversarial payloads & UI prompts)
```
