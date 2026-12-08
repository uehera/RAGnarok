#!/usr/bin/env python3
"""
Stage 5 — Controlled, Budget-Capped Live Groq End-to-End Smoke Test.

Exercises the full Stage 1-4 integrated pipeline against an isolated temp DuckDB
and temp BM25/Dense indexes (never touching production DB or indexes):
1. Ingests 2 clean markdown docs into temp DuckDB + builds temp BM25/Dense indexes.
2. Runs `retrieve_and_assemble_context` (Hybrid + RAES + batched DuckDB EvidenceRegistry).
3. Verifies P6.3 `GatewayEvidenceBundle` + `version_snapshot_hash`.
4. Executes ONE budget-capped (`max_tokens=150`) live Groq call via `UniversalGenerationGateway`.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import ragnarok.retrieval.pipeline as retrieval_pipeline
from ragnarok.core.config import AppConfig
from ragnarok.gateway.contract import GenerationGatewayRequest
from ragnarok.gateway.service import UniversalGenerationGateway
from ragnarok.indexing.reindexer import ReindexService
from ragnarok.ingestion.pipeline import IngestionPipeline
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
from ragnarok.storage.database import get_db_pool
from ragnarok.storage.repository import RelationalRepository

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = (
    REPO_ROOT.parent
    / "dev"
    / "RAES"
    / "phase_06"
    / "P6_5_Retrieval_and_Persistence_Performance_Optimization"
    / "stage5_live_smoke_result.json"
)


async def run_smoke() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ragnarok_stage5_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "stage5_smoke.duckdb"
        bm25_dir = tmp / "bm25"
        dense_dir = tmp / "dense"
        docs_dir = tmp / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        os.environ["DATABASE_URL"] = str(db_path)

        doc1 = docs_dir / "architecture.md"
        doc1.write_text(
            "# RAGnarok Storage Architecture\n\n"
            "RAGnarok uses embedded DuckDB for ACID relational storage of documents, "
            "parent chunks, child chunks, and authoritative evidence records.\n",
            encoding="utf-8",
        )
        doc2 = docs_dir / "raes_security.md"
        doc2.write_text(
            "# RAES Evidence Governance\n\n"
            "Every context block admitted by RAES is bound to a SHA-256 snapshot hash "
            "before reaching UniversalGenerationGateway.\n",
            encoding="utf-8",
        )

        cfg = AppConfig()
        cfg.database.db_path = str(db_path)
        cfg.secrets.database_url = str(db_path)
        cfg.ingestion.staging_directory = str(tmp / "staging")
        cfg.ingestion.raw_directory = str(tmp / "raw")
        cfg.ingestion.parsed_directory = str(tmp / "parsed")
        cfg.generation.max_tokens = 150
        cfg.generation.stream = False

        pool = get_db_pool(str(db_path))
        pool.init_schema(REPO_ROOT / "scripts" / "init_schema.sql")
        repo = RelationalRepository(pool)
        reindexer = ReindexService(
            repository=repo,
            config=cfg,
            bm25_index_dir=bm25_dir,
            dense_index_dir=dense_dir,
        )
        pipeline = IngestionPipeline(config=cfg, repository=repo, reindexer=reindexer)
        pipeline.process_file(doc1)
        pipeline.process_file(doc2)
        indexed_count = pipeline.reindex()

        orig_resolve = retrieval_pipeline.resolve_repo_path

        def _isolated_resolve(rel: str | Path) -> Path:
            s = str(rel)
            if s == "data/indexes/bm25":
                return bm25_dir
            if s == "data/indexes/dense":
                return dense_dir
            return orig_resolve(rel)

        retrieval_pipeline.resolve_repo_path = _isolated_resolve
        try:
            query = (
                "What database does RAGnarok use for ACID relational storage, "
                "and how does RAES bind evidence?"
            )
            context_payload, candidates, timings = retrieve_and_assemble_context(
                query=query,
                config=cfg,
                strategy="hybrid",
                rerank=True,
                budget=2000,
            )
        finally:
            retrieval_pipeline.resolve_repo_path = orig_resolve

        assert context_payload.gateway_bundle is not None
        assert bool(context_payload.gateway_bundle.version_snapshot_hash)

        gateway = UniversalGenerationGateway.from_config(config=cfg)
        gw_req = GenerationGatewayRequest(
            query=query,
            mode="grounded_rag",
            context_payload=context_payload,
            evidence_bundle=context_payload.gateway_bundle,
            stream=False,
        )
        gw_res = await gateway.execute_async(gw_req)
        resp = gw_res.response

        return {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "status": "PASS",
            "temp_db_used": str(db_path),
            "indexed_chunks": indexed_count,
            "retrieved_candidates": len(candidates),
            "selected_parents": len(context_payload.context_blocks),
            "timings_ms": {k: round(v, 2) for k, v in timings.items()},
            "snapshot_hash_prefix": context_payload.gateway_bundle.version_snapshot_hash[:16],
            "verified_item_count": gw_res.verified_item_count,
            "admitted_all": gw_res.admitted_all,
            "version_valid_all": gw_res.version_valid_all,
            "model_used": resp.model_used,
            "fallback_triggered": resp.fallback_triggered,
            "citation_count": len(resp.citations),
            "secrets_redacted": resp.secrets_redacted,
            "answer_preview": resp.answer[:300],
            "safeguards": {
                "raes_enabled": cfg.raes.enabled,
                "j10_enabled": cfg.raes.models.j10.enabled,
                "c09_enabled": cfg.raes.models.c09.enabled,
                "allow_fallback_on_error": cfg.raes.allow_fallback_on_error,
            },
        }


def main() -> None:
    result = asyncio.run(run_smoke())
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
