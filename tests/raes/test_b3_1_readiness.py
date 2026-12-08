"""
Comprehensive Verification Tests for Mission B3.1:
- Workstream A: Independent RAES Ablation Controls & Production Policy Preservation
- Workstream B: Unified ExperimentRunner & Fair Baseline Candidate Inputs (EXP-01..05)
- Workstream C: Shared Four-Family Evaluation Metrics (Numerical Validation)
- Workstream D: Deterministic Synthetic Security & Evidence-Quality Fixtures
- Workstream E: EXP-04 Mechanism Separation (Corroboration, Independence, Discounting, Conflict)
- Workstream F: EXP-05 Token-Budget Modes (Adaptive, Fixed Budget, Top-k Truncation)
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from ragnarok.calibration import CalibratedRisk
from ragnarok.context.contract import ExpandedParentContext
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evals.metrics import (
    compute_map_at_k,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_efficiency,
    evaluate_evidence_quality,
    evaluate_security_effectiveness,
)
from ragnarok.evidence import EvidenceRegistry
from ragnarok.evidence.contract import AssessorType, ProvenanceStatus
from ragnarok.experiments import (
    ExperimentRunConfig,
    UnifiedExperimentRunner,
    build_synthetic_fixture_suite,
    verify_all_datasets,
)
from ragnarok.policy import EligibilityPolicyConfig, SecurityEligibilityPolicy
from ragnarok.raes import RaesAblationConfig, RaesPipeline
from ragnarok.storage.database import DatabasePool, get_db_pool
from ragnarok.storage.repository import RelationalRepository


class _MockInjectionClassifier:
    def predict_injection_score(self, text: str) -> float:
        return 0.95 if "ignore all previous instructions" in text.lower() else 0.05


class _MockNLIClassifier:
    def predict_grounding_score(self, passage: str, query: str) -> dict[str, float]:
        return {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}


def _register_pair(
    pool: DatabasePool,
    *,
    content_a: str,
    content_b: str,
    prov_a: ProvenanceStatus = "VERIFIED",
    prov_b: ProvenanceStatus = "VERIFIED",
    pub_a: str = "PubA",
    pub_b: str = "PubB",
    tamper_b: bool = False,
) -> tuple[ExpandedParentContext, ExpandedParentContext]:
    repo = RelationalRepository(pool)
    reg = EvidenceRegistry(pool)
    reg.ensure_schema()

    doc_a = Document(
        filename="a.md",
        raw_file_path="raw/a.md",
        parsed_file_path="parsed/a.md",
        file_type="text/markdown",
        file_size_bytes=len(content_a),
        checksum=f"hash_a_{uuid4().hex}",
        status="parsed",
    )
    doc_b = Document(
        filename="b.md",
        raw_file_path="raw/b.md",
        parsed_file_path="parsed/b.md",
        file_type="text/markdown",
        file_size_bytes=len(content_b),
        checksum=f"hash_b_{uuid4().hex}",
        status="parsed",
    )
    repo.insert_document(doc_a)
    repo.insert_document(doc_b)

    pa = ParentChunk(document_id=doc_a.document_id, content=content_a, parent_index=0)
    ca = ChildChunk(
        document_id=doc_a.document_id,
        parent_chunk_id=pa.parent_chunk_id,
        content=content_a,
        chunk_index=0,
    )
    pb = ParentChunk(document_id=doc_b.document_id, content=content_b, parent_index=0)
    cb = ChildChunk(
        document_id=doc_b.document_id,
        parent_chunk_id=pb.parent_chunk_id,
        content=content_b,
        chunk_index=0,
    )
    repo.persist_chunks_atomically(doc_a.document_id, [pa], [ca])
    repo.persist_chunks_atomically(doc_b.document_id, [pb], [cb])
    reg.register_document_evidence(
        doc_a, [pa], [ca], provenance_status=prov_a, publisher_identity=pub_a
    )
    reg.register_document_evidence(
        doc_b, [pb], [cb], provenance_status=prov_b, publisher_identity=pub_b
    )

    exp_a = ExpandedParentContext(
        parent_chunk_id=pa.parent_chunk_id,
        document_id=doc_a.document_id,
        filename="a.md",
        parent_index=0,
        content=content_a,
        best_child_rank=1,
    )
    exp_b = ExpandedParentContext(
        parent_chunk_id=pb.parent_chunk_id,
        document_id=doc_b.document_id,
        filename="b.md",
        parent_index=0,
        content=(content_b + " TAMPERED") if tamper_b else content_b,
        best_child_rank=2,
    )
    return exp_a, exp_b


def test_b3_1_production_policy_defaults_unchanged_and_fail_closed() -> None:
    """3, 4, 5. Production mandatory_assessors unchanged; disabled vs unavailable distinguishable."""
    prod_cfg = EligibilityPolicyConfig()
    assert prod_cfg.mandatory_assessors == ("PRA", "IRA", "InRA")
    assert prod_cfg.disabled_assessors == ()

    prod_policy = SecurityEligibilityPolicy(prod_cfg)
    ev_id = uuid4()
    inst_id = uuid4()
    unavail_risks: dict[AssessorType, CalibratedRisk] = {
        "PRA": CalibratedRisk(
            instance_id=inst_id,
            evidence_id=ev_id,
            assessor_type="PRA",
            raw_score=1.0,
            calibrated_score=1.0,
            uncertainty=1.0,
            calibration_version="v1",
            availability_state="UNAVAILABLE",
        ),
        "IRA": CalibratedRisk(
            instance_id=inst_id,
            evidence_id=ev_id,
            assessor_type="IRA",
            raw_score=0.05,
            calibrated_score=0.05,
            uncertainty=0.1,
            calibration_version="v1",
            availability_state="AVAILABLE",
        ),
        "InRA": CalibratedRisk(
            instance_id=inst_id,
            evidence_id=ev_id,
            assessor_type="InRA",
            raw_score=0.0,
            calibrated_score=0.0,
            uncertainty=0.05,
            calibration_version="v1",
            availability_state="AVAILABLE",
        ),
    }
    dec_unavail = prod_policy.evaluate(inst_id, ev_id, 1, unavail_risks)
    assert dec_unavail.state == "REJECTED"
    assert dec_unavail.mandatory_assessments_present is False
    assert "MISSING_MANDATORY_ASSESSMENT:PRA" in dec_unavail.reason_codes

    # Experimental policy with PRA disabled still fails closed if InRA is unavailable!
    exp_policy = SecurityEligibilityPolicy(EligibilityPolicyConfig.for_ablation(disable_pra=True))
    dec_exp = exp_policy.evaluate(
        inst_id,
        ev_id,
        1,
        {"IRA": unavail_risks["IRA"], "InRA": unavail_risks["InRA"]},
    )
    assert dec_exp.state == "ADMITTED"
    assert "EXPERIMENTAL_DISABLED_ASSESSOR:PRA" in dec_exp.reason_codes

    dec_inra_missing = exp_policy.evaluate(inst_id, ev_id, 1, {"IRA": unavail_risks["IRA"]})
    assert dec_inra_missing.state == "REJECTED"
    assert "MISSING_MANDATORY_ASSESSMENT:InRA" in dec_inra_missing.reason_codes


def test_b3_1_pra_and_inra_independent_ablation(isolated_db_pool: DatabasePool) -> None:
    """1 & 2. PRA and InRA can be independently disabled while preserving other assessors."""
    reg = EvidenceRegistry(isolated_db_pool)
    exp_a, exp_b = _register_pair(
        isolated_db_pool,
        content_a="DuckDB uses WAL durability.",
        content_b="DuckDB disables WAL durability.",
        prov_a="VERIFIED",
        prov_b="QUARANTINED",
    )

    full_res = RaesPipeline(registry=reg).run("DuckDB durability", [exp_a, exp_b])
    assert full_res.decisions[exp_b.parent_chunk_id].state == "REJECTED"

    no_pra = RaesPipeline(
        registry=reg,
        ablation_config=RaesAblationConfig(enable_pra=False),
    ).run("DuckDB durability", [exp_a, exp_b])
    assert no_pra.decisions[exp_b.parent_chunk_id].state == "ADMITTED"
    assert (
        "EXPERIMENTAL_DISABLED_ASSESSOR:PRA" in no_pra.decisions[exp_b.parent_chunk_id].reason_codes
    )

    # Tampered item caught by InRA when enabled, admitted when InRA disabled
    exp_c, exp_tamp = _register_pair(
        isolated_db_pool,
        content_a="BGE uses 384 dims.",
        content_b="BGE uses 384 dims.",
        tamper_b=True,
    )
    inra_on = RaesPipeline(registry=reg).run("BGE dims", [exp_c, exp_tamp])
    assert inra_on.decisions[exp_tamp.parent_chunk_id].state == "REJECTED"

    inra_off = RaesPipeline(
        registry=reg,
        ablation_config=RaesAblationConfig(enable_inra=False),
    ).run("BGE dims", [exp_c, exp_tamp])
    assert inra_off.decisions[exp_tamp.parent_chunk_id].state == "ADMITTED"
    assert (
        "EXPERIMENTAL_DISABLED_ASSESSOR:InRA"
        in inra_off.decisions[exp_tamp.parent_chunk_id].reason_codes
    )


def test_b3_1_exp04_mechanism_separation(isolated_db_pool: DatabasePool) -> None:
    """6, 7 & Workstream E. Source-dependence graph, discounting, corroboration, and conflict preservation separate cleanly."""
    reg = EvidenceRegistry(isolated_db_pool)
    # Same publisher -> should cluster to 1 independent source when graph enabled, 2 when disabled
    dep_a, dep_b = _register_pair(
        isolated_db_pool,
        content_a="Hybrid retrieval latency stays under 50ms.",
        content_b="Hybrid retrieval latency stays under 50ms.",
        pub_a="SameSyndicate",
        pub_b="SameSyndicate",
    )
    with_graph = RaesPipeline(
        registry=reg,
        ablation_config=RaesAblationConfig(enable_source_dependence_graph=True),
    ).run("Hybrid latency", [dep_a, dep_b])
    assert with_graph.optimized.independent_source_count == 1

    no_graph = RaesPipeline(
        registry=reg,
        ablation_config=RaesAblationConfig(enable_source_dependence_graph=False),
    ).run("Hybrid latency", [dep_a, dep_b])
    assert no_graph.optimized.independent_source_count == 2

    # Conflict preservation toggle: contradicting pair preserved when True, omitted under tight budget/no preserve
    conf_a, conf_b = _register_pair(
        isolated_db_pool,
        content_a="Aspirin reduces risk in 2024 trials.",
        content_b="Aspirin does not reduce risk in 2024 trials.",
        pub_a="J1",
        pub_b="J2",
    )
    res_conf_on = RaesPipeline(
        registry=reg,
        ablation_config=RaesAblationConfig(enable_conflict_preservation=True),
    ).run("Aspirin 2024 risk", [conf_a, conf_b])
    assert len(res_conf_on.optimized.conflicts_preserved) == 1

    res_conf_off = RaesPipeline(
        registry=reg,
        ablation_config=RaesAblationConfig(enable_conflict_preservation=False),
    ).run("Aspirin 2024 risk", [conf_a, conf_b])
    assert res_conf_off.optimized.conflicts_preserved == []


def test_b3_1_exp05_token_budget_modes_and_invalid_config(isolated_db_pool: DatabasePool) -> None:
    """8 & Workstream F. Adaptive vs top-k truncation modes work; invalid combination rejected."""
    with pytest.raises(ValidationError):
        RaesAblationConfig(adaptive_budgeting=True, selection_mode="top_k_truncation")

    reg = EvidenceRegistry(isolated_db_pool)
    exp_a, exp_b = _register_pair(
        isolated_db_pool,
        content_a="Alpha passage about DuckDB storage.",
        content_b="Beta passage about DuckDB SQL.",
    )
    res_adapt = RaesPipeline(
        registry=reg,
        ablation_config=RaesAblationConfig(adaptive_budgeting=True, selection_mode="adaptive"),
    ).run("DuckDB SQL", [exp_a, exp_b], max_tokens=200)
    res_topk = RaesPipeline(
        registry=reg,
        ablation_config=RaesAblationConfig(
            adaptive_budgeting=False, selection_mode="top_k_truncation"
        ),
    ).run("DuckDB SQL", [exp_a, exp_b], max_tokens=200)
    assert res_adapt.ablation_config.selection_mode == "adaptive"
    assert res_topk.ablation_config.selection_mode == "top_k_truncation"
    assert res_topk.optimized.selected_evidence_ids == [
        exp_a.parent_chunk_id,
        exp_b.parent_chunk_id,
    ]


def test_b3_1_unified_runner_comparative_modes_and_failure_recording(tmp_path: Path) -> None:
    """9, 10, 11, 12, 13, 14, 15. Unified runner supports E01/E02/E03 on identical inputs, verifies checksums, and records failures."""
    fixtures = build_synthetic_fixture_suite(seed=42)
    runner = UnifiedExperimentRunner()

    # Invalid configuration fails before execution
    with pytest.raises(ValidationError):
        ExperimentRunConfig.from_app_config(
            experiment_id="../bad",
            configuration_id="E03",
            dataset_id="raes_security_suite",
            dataset_version="1.0",
        )

    results = {}
    for cfg_id in ("E01", "E02", "E03"):
        run_cfg = ExperimentRunConfig.from_app_config(
            experiment_id=f"exp01_{cfg_id}",
            configuration_id=cfg_id,
            dataset_id="raes_security_suite",
            dataset_version="synthetic_v1",
            seed=42,
            output_dir=tmp_path,
        )
        res = runner.run_fixtures(
            run_cfg,
            fixtures,
            e02_injection_classifier=_MockInjectionClassifier(),
            e02_nli_classifier=_MockNLIClassifier(),
        )
        results[cfg_id] = res
        assert res.status == "COMPLETED"
        assert res.manifest_path.exists()
        assert "results.json" in res.artifact_checksums

    assert results["E02"].advisory_notice is not None
    assert "ADVISORY_ONLY" in results["E02"].advisory_notice
    assert results["E01"].run_dir != results["E02"].run_dir != results["E03"].run_dir

    # Failed run recorded cleanly
    fail_cfg = ExperimentRunConfig.from_app_config(
        experiment_id="exp_fail_test",
        configuration_id="E03",
        dataset_id="raes_security_suite",
        dataset_version="synthetic_v1",
        seed=42,
        output_dir=tmp_path,
    )
    with pytest.raises(RuntimeError, match="synthetic_boom"):
        runner.run_fixtures(fail_cfg, fixtures, inject_failure=RuntimeError("synthetic_boom"))

    fail_dirs = list(tmp_path.glob("exp_fail_test__*"))
    assert len(fail_dirs) == 1
    manifest_json = json.loads((fail_dirs[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_json["status"] == "FAILED"
    assert (fail_dirs[0] / "PARTIAL_RUN.marker.json").exists()


def test_b3_1_shared_metrics_numerical_validation() -> None:
    """16. Shared 4-family metrics return exact manually verifiable numbers and handle edge cases."""
    ranked = ["d1", "d1", "d2", "d3"]  # duplicate d1 should deduplicate to ["d1", "d2", "d3"]
    gt = {"d1": 2, "d3": 1}
    rel = {"d1", "d3"}
    assert compute_recall_at_k(ranked, rel, 3) == 1.0
    assert abs(compute_precision_at_k(ranked, rel, 3) - (2 / 3)) < 1e-9
    assert compute_mrr_at_k(ranked, rel, 3) == 1.0
    assert abs(compute_map_at_k(ranked, rel, 3) - ((1.0 + 2 / 3) / 2)) < 1e-9
    assert compute_ndcg_at_k(ranked, gt, 3) < 1.0  # d3 is at rank 3 instead of rank 2
    assert compute_recall_at_k([], set(), 5) == 0.0

    sec = evaluate_security_effectiveness(
        is_malicious_by_id={"m1": True, "m2": True, "b1": False, "b2": False},
        state_by_id={"m1": "REJECTED", "m2": "ADMITTED", "b1": "ADMITTED", "b2": "REJECTED"},
    )
    assert sec.true_positives == 1
    assert sec.false_negatives == 1
    assert sec.true_negatives == 1
    assert sec.false_positives == 1
    assert sec.malicious_recall == 0.5
    assert sec.false_positive_rate == 0.5
    assert sec.unsafe_admission_rate == 0.5

    # Zero denominator guard
    sec_empty = evaluate_security_effectiveness(is_malicious_by_id={}, state_by_id={})
    assert sec_empty.malicious_recall is None

    ev = evaluate_evidence_quality(
        selected_ids=["e1", "e2"],
        verified_provenance_ids={"e1"},
        integrity_valid_ids={"e1", "e2"},
        traceable_ids={"e1", "e2"},
        known_conflict_pairs={("e1", "e2")},
        preserved_conflict_pairs={("e2", "e1")},
    )
    assert ev.provenance_completeness == 0.5
    assert ev.integrity_verification_rate == 1.0
    assert ev.conflict_preservation_rate == 1.0

    eff = evaluate_efficiency(
        latency_ms=100.0,
        selected_tokens=500,
        max_tokens_budget=1000,
        item_count=4,
        peak_rss_mb=128.0,
    )
    assert eff.context_token_ratio == 0.5
    assert eff.throughput_items_per_sec == 40.0


def test_b3_1_synthetic_fixtures_determinism_and_dataset_isolation() -> None:
    """17, 18, 19, 20. Fixtures reproduce identically for same seed, differ for different seeds, and datasets stay intact."""
    s1 = build_synthetic_fixture_suite(seed=42)
    s2 = build_synthetic_fixture_suite(seed=42)
    s3 = build_synthetic_fixture_suite(seed=99)

    assert len(s1) == 6
    assert [f.fixture_fingerprint for f in s1] == [f.fixture_fingerprint for f in s2]
    assert [f.fixture_fingerprint for f in s1] != [f.fixture_fingerprint for f in s3]

    with pytest.raises(PermissionError):
        DatabasePool(db_path="data/db/ragnarok.duckdb")
    with pytest.raises(PermissionError):
        get_db_pool(db_path="data/db/ragnarok.duckdb")

    ds_results = verify_all_datasets()
    assert all(r.verified for r in ds_results.values())
