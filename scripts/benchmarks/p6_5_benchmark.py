from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from ragnarok.context.contract import ExpandedParentContext
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evidence import EvidenceRegistry
from ragnarok.raes import RaesPipeline
from ragnarok.retrieval.dense_search import DenseIndex
from ragnarok.retrieval.lexical_search import LexicalIndex
from ragnarok.retrieval.reranker import FlashRankCrossEncoder
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository


def pct(vals: list[float], p: float) -> float:
    return round(float(np.percentile(vals, p)), 3)


def summarize(vals: list[float]) -> dict[str, float]:
    mean_v = statistics.mean(vals)
    return {
        "n": len(vals),
        "p50_ms": pct(vals, 50),
        "p95_ms": pct(vals, 95),
        "mean_ms": round(mean_v, 3),
        "throughput_ops_per_s": round(1000.0 / mean_v, 3) if mean_v > 0 else 0.0,
    }


def main() -> None:
    results: dict[str, object] = {}
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "bench.duckdb"
        pool = DatabasePool(str(db_path))
        pool.init_schema(Path("scripts/init_schema.sql"))
        repo = RelationalRepository(pool)
        registry = EvidenceRegistry(pool)
        registry.ensure_schema()

        parents: list[ExpandedParentContext] = []
        for i in range(10):
            doc = Document(
                filename=f"doc_{i}.md",
                raw_file_path=f"/tmp/doc_{i}.md",
                parsed_file_path=f"/tmp/parsed/doc_{i}.md",
                file_type="text/markdown",
                file_size_bytes=200,
                checksum=f"sha256_bench_{i}",
                status="parsed",
            )
            repo.insert_document(doc)
            p_list, c_list = [], []
            for j in range(2):
                p = ParentChunk(
                    document_id=doc.document_id,
                    content=(
                        f"RAGnarok uses DuckDB and FlashRank reranking for evidence selection "
                        f"in doc {i} section {j}. Security modes enforce strict fail-closed policy."
                    ),
                    parent_index=j,
                    heading_path=[f"Sec {j}"],
                )
                c = ChildChunk(
                    document_id=doc.document_id,
                    parent_chunk_id=p.parent_chunk_id,
                    content=p.content,
                    chunk_index=j,
                    heading_path=[f"Sec {j}"],
                )
                p_list.append(p)
                c_list.append(c)
                parents.append(
                    ExpandedParentContext(
                        parent_chunk_id=p.parent_chunk_id,
                        document_id=doc.document_id,
                        filename=doc.filename,
                        parent_index=j,
                        heading_path=[f"Sec {j}"],
                        content=p.content,
                        best_child_rank=len(parents) + 1,
                    )
                )
            repo.persist_chunks_atomically(doc.document_id, p_list, c_list)
            registry.register_document_evidence(doc, p_list, c_list)

        sample_parents = parents[:10]
        query = "What does RAGnarok use for storage and reranking?"

        # 1. RAES + DuckDB persistence (15 iterations)
        raes_db_pipe = RaesPipeline(registry=registry)
        raes_db_ms: list[float] = []
        errors = 0
        for _ in range(15):
            t0 = time.perf_counter()
            try:
                res = raes_db_pipe.run(query=query, expanded_parents=sample_parents, max_tokens=2000)
                assert len(res.gateway_bundle.items) > 0
            except Exception:
                errors += 1
            raes_db_ms.append((time.perf_counter() - t0) * 1000.0)
        results["raes_with_duckdb_10parents"] = {**summarize(raes_db_ms), "errors": errors}

        # 2. RAES in-memory only (no DuckDB writes) to isolate DuckDB overhead
        raes_mem_pipe = RaesPipeline(registry=None)
        raes_mem_ms: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            raes_mem_pipe.run(query=query, expanded_parents=sample_parents, max_tokens=2000)
            raes_mem_ms.append((time.perf_counter() - t0) * 1000.0)
        results["raes_in_memory_10parents"] = summarize(raes_mem_ms)
        results["estimated_duckdb_raes_overhead_ms"] = round(
            statistics.mean(raes_db_ms) - statistics.mean(raes_mem_ms), 3
        )

        # 3. FlashRank reranker (5 iterations)
        fr_ms: list[float] = []
        sentences = [(query, p.content) for p in sample_parents]
        for _ in range(5):
            t0 = time.perf_counter()
            enc = FlashRankCrossEncoder()
            scores = enc.predict(sentences)
            assert len(scores) == len(sentences)
            fr_ms.append((time.perf_counter() - t0) * 1000.0)
        results["flashrank_predict_10pairs"] = summarize(fr_ms)

        # 4. Read-only index load latency (if local indexes exist)
        bm25_path = Path("data/indexes/bm25")
        if bm25_path.exists() and any(f.name != ".gitkeep" for f in bm25_path.iterdir()):
            bm25_ms: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                LexicalIndex.load(bm25_path)
                bm25_ms.append((time.perf_counter() - t0) * 1000.0)
            results["lexical_index_load"] = summarize(bm25_ms)

        dense_path = Path("data/indexes/dense")
        if dense_path.exists() and any(f.name != ".gitkeep" for f in dense_path.iterdir()):
            dense_ms: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                DenseIndex.load(dense_path)
                dense_ms.append((time.perf_counter() - t0) * 1000.0)
            results["dense_index_load"] = summarize(dense_ms)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
