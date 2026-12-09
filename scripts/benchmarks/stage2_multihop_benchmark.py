from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from ragnarok.core.config import AppConfig
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.indexing.dense import DenseIndex
from ragnarok.indexing.lexical import LexicalIndex
from ragnarok.retrieval.dense_search import DenseSearcher
from ragnarok.retrieval.fusion import HybridFusionService
from ragnarok.retrieval.lexical_search import LexicalSearcher
from ragnarok.retrieval.multihop import run_multihop_search
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository


def pct(vals: list[float], p: float) -> float:
    return round(float(np.percentile(vals, p)), 3)


def main() -> None:
    mh_all = json.loads(Path("data/benchmarks/multihop_rag/MultiHopRAG.json").read_text())
    corpus = json.loads(Path("data/benchmarks/multihop_rag/corpus.json").read_text())
    embeddings = np.load("data/benchmarks/multihop_rag/corpus_embeddings.npy")

    # Select 30 non-null queries (10 inference, 10 comparison, 10 temporal)
    queries = []
    for qt in ("inference_query", "comparison_query", "temporal_query"):
        qs = [q for q in mh_all if q.get("question_type") == qt and q.get("evidence_list")]
        queries.extend(qs[:10])

    cfg = AppConfig()
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        pool = DatabasePool(str(td_path / "mh_bench.duckdb"))
        pool.init_schema(Path("scripts/init_schema.sql"))
        repo = RelationalRepository(pool)

        doc_id_by_url: dict[str, object] = {}
        doc_id_by_title: dict[str, object] = {}
        all_children: list[ChildChunk] = []

        for idx, art in enumerate(corpus):
            body = f"{art.get('title', '')}\n{art.get('source', '')}\n{art.get('body', '')}".strip()
            doc = Document(
                filename=f"art_{idx}.txt",
                raw_file_path=f"/tmp/art_{idx}.txt",
                parsed_file_path=f"/tmp/parsed/art_{idx}.txt",
                file_type="text/plain",
                file_size_bytes=len(body),
                checksum=f"mh_sha_{idx}",
                status="parsed",
            )
            repo.insert_document(doc)
            p = ParentChunk(document_id=doc.document_id, content=body[:2000], parent_index=0, heading_path=[art.get("title", "Article")])
            c = ChildChunk(document_id=doc.document_id, parent_chunk_id=p.parent_chunk_id, content=body[:1200], chunk_index=0, heading_path=[art.get("title", "Article")])
            repo.persist_chunks_atomically(doc.document_id, [p], [c])
            all_children.append(c)
            if art.get("url"):
                doc_id_by_url[art["url"]] = doc.document_id
            if art.get("title"):
                doc_id_by_title[art["title"]] = doc.document_id

        bm25_dir = td_path / "bm25"
        dense_dir = td_path / "dense"
        lex_idx = LexicalIndex(config=cfg.lexical_retrieval)
        lex_idx.build(all_children)
        lex_idx.save(bm25_dir)

        dense_idx = DenseIndex(config=cfg.dense_retrieval)
        dense_idx.build(all_children)
        dense_idx.save(dense_dir)

        lex_searcher = LexicalSearcher(index=lex_idx, repository=repo, config=cfg.lexical_retrieval)
        dense_searcher = DenseSearcher(index=dense_idx, repository=repo, config=cfg.dense_retrieval)
        fusion = HybridFusionService(
            lexical_searcher=lex_searcher,
            dense_searcher=dense_searcher,
            config=cfg.hybrid_retrieval,
        )

        def eval_mode(use_multi_hop: bool) -> dict[str, object]:
            all_hits = 0
            any_hits = 0
            coverages: list[float] = []
            lat_ms: list[float] = []
            for q in queries:
                ev_docs = set()
                for ev in q["evidence_list"]:
                    did = doc_id_by_url.get(ev.get("url", "")) or doc_id_by_title.get(ev.get("title", ""))
                    if did is not None:
                        ev_docs.add(did)
                if not ev_docs:
                    continue
                t0 = time.perf_counter()
                if use_multi_hop:
                    cands = run_multihop_search(
                        q["query"],
                        lambda sq, k: fusion.search(query=sq, top_k=k),
                        per_hop_k=15,
                        final_top_k=15,
                        max_per_doc=2,
                        rrf_k=cfg.hybrid_retrieval.k,
                    )
                else:
                    cands = fusion.search(query=q["query"], top_k=15)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                got_docs = {c.document_id for c in cands}
                matched = len(ev_docs & got_docs)
                coverages.append(matched / len(ev_docs))
                if matched == len(ev_docs):
                    all_hits += 1
                if matched > 0:
                    any_hits += 1
            n = len(coverages)
            return {
                "n": n,
                "all_evidence_recall@15": round(all_hits / n, 4),
                "any_evidence_recall@15": round(any_hits / n, 4),
                "mean_article_coverage@15": round(statistics.mean(coverages), 4),
                "p50_ms": pct(lat_ms, 50),
                "p95_ms": pct(lat_ms, 95),
            }

        out = {
            "corpus_articles": len(corpus),
            "dense_vector_count": int(embeddings.shape[0]),
            "queries_evaluated": len(queries),
            "single_shot_hybrid": eval_mode(False),
            "multi_hop_bridge_hybrid": eval_mode(True),
        }
        Path(
            "data/benchmarks/phase_06/stage2_multihop_benchmark.json"
        ).write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
