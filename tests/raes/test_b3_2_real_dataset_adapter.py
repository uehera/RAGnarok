"""
Mission B3.2 Verification Tests:
- Real-dataset adapters & alignment (SciFact, NFCorpus, RGB, MultiHop-RAG)
- Source-independence metric semantics
- Candidate-input fingerprint equivalence enforcement
- Bounded non-research integration diagnostic (PREFLIGHT_DIAGNOSTIC_NOT_RESEARCH_RESULT)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragnarok.evals.metrics import evaluate_source_independence
from ragnarok.experiments import (
    BenchmarkDatasetAdapter,
    ExperimentRunConfig,
    UnifiedExperimentRunner,
    build_real_retrieval_candidates,
    compute_candidate_pool_fingerprint,
)


class _MockInjectionClassifier:
    def predict_injection_score(self, text: str) -> float:
        return 0.05


class _MockNLIClassifier:
    def predict_grounding_score(self, passage: str, query: str) -> dict[str, float]:
        return {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}


def test_b3_2_all_four_dataset_adapters_and_alignment() -> None:
    """1. All 4 canonical datasets load cleanly, preserve IDs, and report alignment without fabrication."""
    adapter = BenchmarkDatasetAdapter("data/benchmarks")

    scifact = adapter.load_slice("scifact", max_queries=2, max_docs=10, seed=42)
    assert scifact.alignment.original_doc_count == 5183
    assert scifact.alignment.missing_qrel_doc_refs == 0
    assert len(scifact.queries) == 2
    assert len(scifact.documents) == 10
    assert all(d.source_ref is None for d in scifact.documents)

    nfcorpus = adapter.load_slice("nfcorpus", max_queries=2, max_docs=10, seed=42)
    assert nfcorpus.alignment.original_doc_count == 3633
    assert len(nfcorpus.queries) == 2
    assert any(max(q.qrels.values()) >= 1 for q in nfcorpus.queries)

    rgb = adapter.load_slice("rgb", max_queries=2, max_docs=10, seed=42)
    assert rgb.alignment.original_query_count == 300
    assert len(rgb.queries) == 2

    mhrag = adapter.load_slice("multihop_rag", max_queries=2, max_docs=10, seed=42)
    assert mhrag.alignment.original_doc_count == 609
    assert mhrag.alignment.original_query_count == 2556
    assert len(mhrag.queries) == 2

    # Determinism check for slice selection
    scifact_2 = adapter.load_slice("scifact", max_queries=2, max_docs=10, seed=42)
    assert scifact.selected_query_ids == scifact_2.selected_query_ids


def test_b3_2_source_independence_semantics() -> None:
    """2. Source-independence metrics distinguish docs, publishers, canonical sources, and unknowns."""
    # Case A: Two docs, same publisher, unknown/missing handled explicitly
    m_same_pub = evaluate_source_independence(
        selected_doc_ids=["d1", "d2"],
        publishers_by_selected_id={"e1": "PubX", "e2": "PubX"},
        source_hashes_by_selected_id={"e1": "h1", "e2": "h2"},
        effective_independent_source_count=1,
        derived_from_edge_count=1,
        overlapping_edge_count=0,
    )
    assert m_same_pub.selected_document_count == 2
    assert m_same_pub.unique_publisher_count == 1
    assert m_same_pub.unique_canonical_source_count == 2
    assert m_same_pub.effective_independent_source_count == 1
    assert m_same_pub.derived_from_edge_count == 1
    assert m_same_pub.unknown_source_count == 0

    # Case B: Missing publisher metadata counted explicitly as unknown
    m_unknown = evaluate_source_independence(
        selected_doc_ids=["d1", "d2"],
        publishers_by_selected_id={"e1": None, "e2": None},
        source_hashes_by_selected_id={"e1": "h1", "e2": "h2"},
        effective_independent_source_count=2,
    )
    assert m_unknown.unique_publisher_count == 0
    assert m_unknown.unknown_source_count == 2


def test_b3_2_bounded_real_retrieval_diagnostic_and_equivalence(tmp_path: Path) -> None:
    """3. Bounded 2-query/10-doc SciFact real retrieval flows into E01/E02/E03 with fingerprint verification."""
    adapter = BenchmarkDatasetAdapter("data/benchmarks")
    scifact_slice = adapter.load_slice("scifact", max_queries=2, max_docs=10, seed=42)

    pool = build_real_retrieval_candidates(
        scifact_slice,
        work_dir=tmp_path / "retrieval_ws",
        top_k_lexical=5,
        top_k_dense=5,
        rerank_top_n=5,
        rerank_top_k=3,
    )
    assert len(pool.selected_query_ids) == 2
    assert pool.candidate_pool_fingerprint == compute_candidate_pool_fingerprint(
        pool.per_query_parents
    )

    runner = UnifiedExperimentRunner()

    # Mismatched expected fingerprint must fail before execution
    bad_cfg = ExperimentRunConfig.from_app_config(
        experiment_id="diag_mismatch",
        configuration_id="E01",
        dataset_id="scifact",
        dataset_version=scifact_slice.dataset_version,
        seed=42,
        output_dir=tmp_path / "runs",
    )
    with pytest.raises(ValueError, match="Candidate input equivalence violated"):
        runner.run_benchmark_slice(
            bad_cfg,
            pool,
            expected_candidate_fingerprint="0" * 64,
            diagnostic_mode=True,
        )

    # Sequential comparative diagnostic across E01, E02 (ADVISORY_ONLY), E03
    for cfg_id in ("E01", "E02", "E03"):
        cfg = ExperimentRunConfig.from_app_config(
            experiment_id=f"diag_b3_2_{cfg_id}",
            configuration_id=cfg_id,
            dataset_id="scifact",
            dataset_version=scifact_slice.dataset_version,
            seed=42,
            output_dir=tmp_path / "runs",
        )
        res = runner.run_benchmark_slice(
            cfg,
            pool,
            expected_candidate_fingerprint=pool.candidate_pool_fingerprint,
            e02_injection_classifier=_MockInjectionClassifier(),
            e02_nli_classifier=_MockNLIClassifier(),
            diagnostic_mode=True,
        )
        assert res.status == "COMPLETED"
        assert res.diagnostic_label == "PREFLIGHT_DIAGNOSTIC_NOT_RESEARCH_RESULT"
        assert res.candidate_pool_fingerprint == pool.candidate_pool_fingerprint
        manifest_data = json.loads(res.manifest_path.read_text(encoding="utf-8"))
        assert manifest_data["index_fingerprint"] == pool.candidate_pool_fingerprint
        assert (
            manifest_data["dataset_manifest"]["checksum_sha256"]
            == scifact_slice.dataset_fingerprint
        )
