"""
Stage 2 — Deterministic Multi-Hop Retrieval Unit & Bridge-Recovery Tests.
"""

from __future__ import annotations

from uuid import uuid4

from ragnarok.core.config import AppConfig
from ragnarok.retrieval.contract import ChildResultCandidate
from ragnarok.retrieval.multihop import (
    decompose_multihop_clauses,
    extract_bridge_terms,
    fuse_multihop_candidates,
    run_multihop_search,
)


def test_stage2_multihop_defaults_and_clause_decomposition() -> None:
    cfg = AppConfig()
    assert cfg.hybrid_retrieval.enable_multi_hop is False
    assert cfg.hybrid_retrieval.multi_hop_max_per_doc == 2

    q = (
        "Does the Fox News article praise Lainey Wilson, while the Essentially Sports "
        "article discusses CM Punk returning to WWE?"
    )
    clauses = decompose_multihop_clauses(q, max_subqueries=3)
    assert clauses[0] == q
    assert len(clauses) >= 2
    assert any("Essentially Sports" in c for c in clauses[1:])


def test_stage2_bridge_term_extraction_and_diversity_cap() -> None:
    q = "Who persuaded his MIT friend to join Alameda?"
    passages = [
        "Sam Bankman-Fried persuaded Adam Yedidia to join Alameda Research and FTX.",
        "Adam Yedidia later testified about Sam Bankman-Fried.",
    ]
    terms = extract_bridge_terms(q, passages, max_terms=4)
    assert "Sam Bankman-Fried" in terms or "Adam Yedidia" in terms

    doc1, doc2 = uuid4(), uuid4()
    list_a = [
        ChildResultCandidate(chunk_id=uuid4(), parent_chunk_id=uuid4(), document_id=doc1, content="a1"),
        ChildResultCandidate(chunk_id=uuid4(), parent_chunk_id=uuid4(), document_id=doc1, content="a2"),
        ChildResultCandidate(chunk_id=uuid4(), parent_chunk_id=uuid4(), document_id=doc1, content="a3"),
        ChildResultCandidate(chunk_id=uuid4(), parent_chunk_id=uuid4(), document_id=doc2, content="b1"),
    ]
    fused = fuse_multihop_candidates([list_a], max_per_doc=2, top_k=3)
    assert len(fused) == 3
    assert sum(1 for c in fused if c.document_id == doc1) == 2
    assert sum(1 for c in fused if c.document_id == doc2) == 1


def test_stage2_run_multihop_search_recovers_second_hop() -> None:
    doc1, doc2 = uuid4(), uuid4()
    c1 = ChildResultCandidate(
        chunk_id=uuid4(),
        parent_chunk_id=uuid4(),
        document_id=doc1,
        content="Sam Bankman-Fried founded Alameda Research before FTX.",
    )
    c2 = ChildResultCandidate(
        chunk_id=uuid4(),
        parent_chunk_id=uuid4(),
        document_id=doc2,
        content="Alameda Research received special allow_negative privileges on FTX.",
    )

    def _mock_search(q: str, k: int) -> list[ChildResultCandidate]:
        if "Alameda Research" in q and "Bankman-Fried" in q:
            return [c2, c1]
        return [c1]

    res = run_multihop_search("Who founded the firm given special privileges?", _mock_search, final_top_k=5)
    assert {c.document_id for c in res} == {doc1, doc2}
