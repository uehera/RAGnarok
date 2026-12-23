"""Unit tests for query-aware weighted RRF, smart budget packing, dedup, and lost-in-middle ordering."""

from __future__ import annotations

from uuid import uuid4

from ragnarok.context.budget import budget_parent_contexts
from ragnarok.context.contract import ExpandedParentContext
from ragnarok.context.service import deduplicate_near_duplicate_parents, order_lost_in_middle
from ragnarok.retrieval.fusion import (
    ChildResultCandidate,
    infer_rrf_query_weights,
    reciprocal_rank_fusion,
)


class _WordCounter:
    def count_tokens(self, text: str) -> int:
        return len((text or "").split())


def _parent(idx: int, text: str) -> ExpandedParentContext:
    return ExpandedParentContext(
        parent_chunk_id=uuid4(),
        document_id=uuid4(),
        filename=f"doc_{idx}.md",
        parent_index=0,
        heading_path=[f"H{idx}"],
        content=text,
        best_child_rank=idx,
        matched_children=[],
    )


def test_weighted_query_aware_rrf() -> None:
    lex_w, dense_w = infer_rrf_query_weights("Check port 8443 in service_endpoints.csv")
    assert lex_w > dense_w

    lex_w2, dense_w2 = infer_rrf_query_weights("Explain how zero trust architecture works")
    assert dense_w2 > lex_w2

    c_lex = ChildResultCandidate(
        chunk_id=uuid4(), document_id=uuid4(), parent_chunk_id=uuid4(), content="port 8443", bm25_rank=1
    )
    c_den = ChildResultCandidate(
        chunk_id=uuid4(), document_id=uuid4(), parent_chunk_id=uuid4(), content="zero trust", dense_rank=1
    )
    fused = reciprocal_rank_fusion([c_lex], [c_den], k=60, lexical_weight=1.25, dense_weight=0.90)
    assert fused[0].chunk_id == c_lex.chunk_id


def test_smart_budget_backfill_and_oversize_first_parent() -> None:
    counter = _WordCounter()
    p1 = _parent(1, " ".join(["alpha"] * 6))
    p2 = _parent(2, " ".join(["beta"] * 6))  # skipped under budget=10
    p3 = _parent(3, " ".join(["gamma"] * 3))  # fits in remaining 4 tokens!

    res = budget_parent_contexts(
        [p1, p2, p3], max_tokens=10, token_counter=counter, allow_backfill=True
    )
    assert [p.parent_chunk_id for p in res.selected_parents] == [p1.parent_chunk_id, p3.parent_chunk_id]
    assert res.total_tokens == 9

    # Oversize first parent is cleanly bounded instead of returning empty
    huge = _parent(1, " ".join(["word"] * 25))
    res_huge = budget_parent_contexts(
        [huge], max_tokens=8, token_counter=counter, allow_backfill=True, truncate_oversize_first=True
    )
    assert len(res_huge.selected_parents) == 1
    assert res_huge.total_tokens == 8


def test_near_duplicate_suppression_and_lost_in_middle_ordering() -> None:
    p1 = _parent(1, "Quantum Mesh gateway listens on port 8443 with mTLS enabled")
    p2_dup = _parent(2, "Quantum Mesh gateway listens on port 8443 with mTLS enabled")
    p3 = _parent(3, "CipherVault v4 rotates certificates every 12 hours")
    p4 = _parent(4, "Platform Security Team owns the 15 minute remediation SLA")

    deduped = deduplicate_near_duplicate_parents([p1, p2_dup, p3, p4])
    assert len(deduped) == 3

    reordered, counts = order_lost_in_middle(deduped, [10, 8, 9])
    assert [p.best_child_rank for p in reordered] == [1, 4, 3]
    assert counts == [10, 9, 8]


def test_citation_normalization_ghost_stripping_and_coverage() -> None:
    from ragnarok.generation.citations import (
        compute_citation_coverage,
        extract_citation_indices,
        normalize_citation_markers,
        strip_ghost_citations,
    )

    raw = "Quantum-Mesh runs on port 8443 [1, 2] during [1990-2025] and supports [1-3] and [99]."
    norm = normalize_citation_markers(raw)
    assert "[1][2]" in norm
    assert "[1][2][3]" in norm
    assert "[1990-2025]" in norm
    assert extract_citation_indices(raw) == [1, 2, 3, 99]

    stripped = strip_ghost_citations(norm, [99])
    assert "[99]" not in stripped
    assert "[1][2]" in stripped

    cov = compute_citation_coverage(
        "Quantum-Mesh uses port 8443 for ingress [1]. CipherVault rotates keys every 12 hours."
    )
    assert cov == 0.5


def test_ollama_fallback_appended_when_configured(monkeypatch) -> None:
    from ragnarok.core.config import GenerationConfig
    from ragnarok.generation.generator import AnswerGenerator

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    gen = AnswerGenerator(config=GenerationConfig())
    models = gen._build_model_list()
    assert "ollama_chat/llama3.2" in models
