"""Unit tests for DuckDB alignment + USearch INT8 + Tantivy incremental indexing."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import duckdb
import numpy as np

from ragnarok.core.config import AppConfig, DenseRetrievalConfig, IndexingConfig
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.indexing.reindexer import ReindexService
from ragnarok.indexing.tantivy_lexical import TantivyLexicalIndex
from ragnarok.indexing.usearch_dense import USearchDenseIndex
from ragnarok.storage.database import close_all_pools, get_db_pool
from ragnarok.storage.repository import (
    RelationalRepository,
    compute_vector_key,
    ensure_duckdb_indexing_columns,
)


class _DeterministicEmbedder:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), 8), dtype=np.float32)
        for i, t in enumerate(texts):
            low = t.lower()
            if "quantum" in low or "8443" in low:
                vecs[i, 0] = 1.0
            if "nebula" in low or "ciphervault" in low:
                vecs[i, 1] = 1.0
            if "duckdb" in low or "columnar" in low:
                vecs[i, 2] = 1.0
            if vecs[i].sum() == 0:
                vecs[i, 3] = 1.0
        return vecs


def _make_chunk(doc_id, parent_id, idx: int, text: str) -> ChildChunk:
    return ChildChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        parent_chunk_id=parent_id,
        content=text,
        chunk_index=idx,
        heading_path=["Spec"],
    )


def test_tantivy_incremental_add_search_and_delete(tmp_path: Path) -> None:
    idx = TantivyLexicalIndex(index_dir=tmp_path / "tantivy")
    d1, d2 = uuid4(), uuid4()
    c1 = _make_chunk(d1, uuid4(), 0, "Quantum-Mesh listens on port 8443.")
    c2 = _make_chunk(d2, uuid4(), 0, "DuckDB executes columnar vectorized queries.")

    idx.build([c1])
    assert idx.add_chunks([c2]) == 1

    hits_q = idx.search("Quantum-Mesh 8443", top_k=5)
    assert hits_q and hits_q[0][0] == c1.chunk_id

    idx.delete_document(d1)
    assert idx.search("Quantum-Mesh", top_k=5) == []
    hits_d = idx.search("DuckDB", top_k=5)
    assert hits_d and hits_d[0][0] == c2.chunk_id


def test_usearch_int8_incremental_add_search_and_delete(tmp_path: Path) -> None:
    cfg = DenseRetrievalConfig(vector_dimension=8)
    idx = USearchDenseIndex(
        config=cfg,
        index_path=tmp_path / "usearch" / "vectors.usearch",
        dtype="i8",
        embedder=_DeterministicEmbedder(),
    )
    d1, d2 = uuid4(), uuid4()
    c1 = _make_chunk(d1, uuid4(), 0, "Quantum-Mesh port 8443")
    c2 = _make_chunk(d2, uuid4(), 0, "DuckDB columnar storage")

    idx.build([c1])
    idx.add_chunks([c2])

    hits = idx.search("Quantum-Mesh 8443", top_k=2)
    assert hits and hits[0][0] == c1.chunk_id

    reloaded = USearchDenseIndex.load(
        index_path=tmp_path / "usearch" / "vectors.usearch",
        config=cfg,
        dtype="i8",
        embedder=_DeterministicEmbedder(),
    )
    assert len(reloaded.index) == 2

    removed = reloaded.delete_keys([compute_vector_key(c1.chunk_id)])
    assert removed == 1
    assert len(reloaded.index) == 1


def test_duckdb_alignment_and_incremental_reindexer(tmp_path: Path) -> None:
    db_file = tmp_path / "test_mig.duckdb"
    conn = duckdb.connect(str(db_file))
    conn.execute(Path("scripts/init_schema.sql").read_text(encoding="utf-8"))
    conn.close()

    pool = get_db_pool(str(db_file))
    ensure_duckdb_indexing_columns(pool)
    repo = RelationalRepository(pool)

    doc = Document(
        document_id=uuid4(),
        filename="nebula.md",
        raw_file_path=str(tmp_path / "nebula.md"),
        parsed_file_path=str(tmp_path / "nebula.md"),
        file_type="text/markdown",
        file_size_bytes=120,
        checksum="abc123",
        status="parsed",
    )
    repo.insert_document(doc)
    parent = ParentChunk(
        parent_chunk_id=uuid4(),
        document_id=doc.document_id,
        content="Project Nebula uses CipherVault v4.",
        parent_index=0,
        heading_path=["Nebula"],
    )
    child = _make_chunk(doc.document_id, parent.parent_chunk_id, 0, "Project Nebula uses CipherVault v4.")
    repo.persist_chunks_atomically(
        document_id=doc.document_id, parent_chunks=[parent], child_chunks=[child]
    )

    vkeys, cids = repo.get_document_index_keys(doc.document_id)
    assert len(vkeys) == 1
    assert cids == [child.chunk_id]
    hydrated = repo.get_child_chunks_by_vector_keys(vkeys)
    assert child.chunk_id == hydrated[vkeys[0]].chunk_id

    cfg = AppConfig(
        dense_retrieval=DenseRetrievalConfig(vector_dimension=8),
        indexing=IndexingConfig(
            backend="tantivy_usearch",
            usearch_dtype="i8",
            tantivy_dir=str(tmp_path / "tantivy"),
            usearch_path=str(tmp_path / "usearch" / "vectors.usearch"),
        ),
    )
    reindexer = ReindexService(
        repository=repo,
        config=cfg,
        embedder=_DeterministicEmbedder(),
    )
    assert reindexer.reindex_document(doc.document_id) == 1

    repo.delete_document(doc.document_id)
    assert reindexer.delete_document_from_indexes(doc.document_id, vkeys) == 0
    close_all_pools()


def test_multi_file_doc_filter_and_per_doc_diversity() -> None:
    from ragnarok.retrieval.fusion import ChildResultCandidate
    from ragnarok.retrieval.pipeline import (
        _apply_per_doc_diversity,
        extract_document_filter,
        extract_document_filters,
    )

    d1, d2 = uuid4(), uuid4()
    docs = [
        Document(
            document_id=d1,
            filename="service_endpoints.csv",
            raw_file_path="a.csv",
            parsed_file_path="a.md",
            file_type="text/csv",
            file_size_bytes=10,
            checksum="c1",
            status="parsed",
        ),
        Document(
            document_id=d2,
            filename="gateway_policy.json",
            raw_file_path="b.json",
            parsed_file_path="b.md",
            file_type="application/json",
            file_size_bytes=10,
            checksum="c2",
            status="parsed",
        ),
    ]
    q = "What port and rate limit are in service_endpoints.csv and gateway_policy.json?"
    assert extract_document_filters(q, None, all_docs=docs) == [
        "service_endpoints.csv",
        "gateway_policy.json",
    ]
    assert extract_document_filter(q, None, all_docs=docs) == "service_endpoints.csv"

    # Per-doc diversity prevents 4 chunks from d1 from crowding out d2 in top_k=3
    cands = [
        ChildResultCandidate(chunk_id=uuid4(), document_id=d1, parent_chunk_id=uuid4(), content="a1", fusion_score=0.9, fusion_rank=1),
        ChildResultCandidate(chunk_id=uuid4(), document_id=d1, parent_chunk_id=uuid4(), content="a2", fusion_score=0.8, fusion_rank=2),
        ChildResultCandidate(chunk_id=uuid4(), document_id=d1, parent_chunk_id=uuid4(), content="a3", fusion_score=0.7, fusion_rank=3),
        ChildResultCandidate(chunk_id=uuid4(), document_id=d2, parent_chunk_id=uuid4(), content="b1", fusion_score=0.6, fusion_rank=4),
    ]
    diverse = _apply_per_doc_diversity(cands, max_per_doc=2, top_k=3)
    assert {c.document_id for c in diverse} == {d1, d2}
