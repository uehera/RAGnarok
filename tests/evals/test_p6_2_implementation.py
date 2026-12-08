"""Comprehensive offline validation suite for P6.2 Targeted Corrections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ragnarok.core.config import AppConfig
from ragnarok.evals.generation_eval import (
    MultiHopRAGDatasetAdapter,
    NormalizedBenchmarkRecord,
    RGBDatasetAdapter,
)
from ragnarok.evals.p6_2_corpus import MultiHopSharedCorpusBuilder, RGBSharedCorpusBuilder
from ragnarok.evals.p6_2_generation_controls import (
    APPROVED_P6_2_MODEL,
    SingleModelPolicyError,
)
from ragnarok.evals.p6_2_metrics import (
    AdjudicationRecord,
    AnnotationValidationError,
    AnnotationValidator,
    AtomicClaimAnnotation,
    ClaimSupportLabel,
    ConsensusRecord,
    ConsensusStatus,
    P62SemanticMetricsCalculator,
    QueryAnnotation,
)
from ragnarok.evals.p6_2_runner import (
    BudgetExceededError,
    CredentialAuthorizationError,
    CredentialAuthorizationRecord,
    P62BudgetController,
    P62CredentialGovernanceRegistry,
    P62EvaluationRunner,
    P62PilotSelector,
    PilotSelectionError,
    default_mock_chunk_stream_factory,
)


@pytest.fixture(autouse=True)
def _forbid_prod_db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGNAROK_FORBID_PROD_DB", "1")


def test_corpus_builders_and_rgb_conflict_exclusion(tmp_path: Path) -> None:
    rgb_res = RGBSharedCorpusBuilder().build()
    assert rgb_res.manifest.unique_documents == 11065
    assert rgb_res.manifest.duplicate_count == 576
    assert rgb_res.manifest.conflict_count == 2
    assert rgb_res.manifest.leakage_check_passed is True
    assert rgb_res.query_relevance["207"]["pilot_eligible"] is False
    assert rgb_res.query_relevance["208"]["pilot_eligible"] is False
    assert rgb_res.manifest.corpus_sha256 == RGBSharedCorpusBuilder().build().manifest.corpus_sha256

    mh_res = MultiHopSharedCorpusBuilder().build()
    assert mh_res.manifest.unique_documents == 609
    assert mh_res.manifest.missing_reference_count == 0
    assert mh_res.manifest.leakage_check_passed is True


def test_correction_a_budget_connected_and_persisted(tmp_path: Path) -> None:
    sub_corpus_path = tmp_path / "mini_corpus.json"
    sub_corpus_path.write_text(json.dumps([
        {"url": "https://ex/1", "title": "T1", "source": "S1", "category": "tech", "published_at": "2026-01-01", "body": "RAGnarok enforces strict evidence provenance."},
        {"url": "https://ex/2", "title": "T2", "source": "S2", "category": "tech", "published_at": "2026-01-02", "body": "MultiHop-RAG bridges multiple evidence articles."},
    ]))
    sub_q_path = tmp_path / "mini_q.json"
    sub_q_path.write_text(json.dumps([
        {"query": "How does RAGnarok enforce provenance?", "answer": "Provenance.", "question_type": "inference_query", "evidence_list": [{"url": "https://ex/1", "fact": "provenance"}]},
        {"query": "What does MultiHop-RAG do?", "answer": "Bridges.", "question_type": "inference_query", "evidence_list": [{"url": "https://ex/2", "fact": "bridges"}]},
    ]))
    corpus = MultiHopSharedCorpusBuilder(sub_corpus_path, sub_q_path).build()
    recs, _ = MultiHopRAGDatasetAdapter(sub_q_path).load()

    cfg = AppConfig()
    cfg.generation.model = APPROVED_P6_2_MODEL
    cfg.generation.fallbacks.enabled = False
    cfg.generation.fallbacks.models = []

    # 1. Actual usage recorded & persisted across resume without double counting
    budget = P62BudgetController(max_input_tokens_per_record=6000, max_output_tokens_per_record=1000, pilot_contingency_tokens=5000)
    runner = P62EvaluationRunner(tmp_path / "runs", budget=budget)
    runner.run_over_shared_corpus(
        run_id="r_usage",
        corpus=corpus,
        records=recs[:1],
        chunk_stream_factory=default_mock_chunk_stream_factory(usage={"prompt_tokens": 110, "completion_tokens": 15, "total_tokens": 125}),
        cfg=cfg,
        rerank=False,
    )
    assert runner.budget.actual_cumulative_tokens == 125

    # Resume with second record -> preserves 125 + adds 125 = 250
    runner2 = P62EvaluationRunner(tmp_path / "runs")
    runner2.run_over_shared_corpus(
        run_id="r_usage",
        corpus=corpus,
        records=recs,
        chunk_stream_factory=default_mock_chunk_stream_factory(usage={"prompt_tokens": 110, "completion_tokens": 15, "total_tokens": 125}),
        cfg=cfg,
        rerank=False,
        resume=True,
    )
    assert runner2.budget.actual_cumulative_tokens == 250
    assert len(runner2.budget.recorded_attempt_ids) == 2

    # 2. Missing usage applies conservative fallback without treating usage as zero
    b_miss = P62BudgetController(pilot_contingency_tokens=5000)
    b_miss.record_attempt_usage(attempt_id="att_m1", prompt_tokens=None, completion_tokens=None, total_tokens=None, estimated_input_tokens=200)
    b_miss.record_attempt_usage(attempt_id="att_m1", prompt_tokens=None, completion_tokens=None, total_tokens=None, estimated_input_tokens=200)  # no double count
    assert b_miss.missing_usage_attempts == 1
    assert b_miss.conservative_cumulative_tokens == 1200

    # 3. Budget exceeded blocks BEFORE calling generation client
    called = False

    async def _never_called(_m, _msgs, _p):
        nonlocal called
        called = True
        yield {"choices": [{"delta": {"content": "x"}}]}

    runner_blk = P62EvaluationRunner(tmp_path / "runs_blk", budget=P62BudgetController(max_input_tokens_per_record=5))
    with pytest.raises(BudgetExceededError):
        runner_blk.run_over_shared_corpus(run_id="r_blk", corpus=corpus, records=recs[:1], chunk_stream_factory=_never_called, cfg=cfg, rerank=False)
    assert called is False


def test_correction_b_end_to_end_streaming_usage_and_errors(tmp_path: Path) -> None:
    sub_corpus_path = tmp_path / "c.json"
    sub_corpus_path.write_text(json.dumps([{"url": "https://ex/1", "title": "T1", "source": "S1", "category": "tech", "published_at": "2026-01-01", "body": "RAGnarok evidence passage."}]))
    sub_q_path = tmp_path / "q.json"
    sub_q_path.write_text(json.dumps([{"query": "What is RAGnarok?", "answer": "Evidence.", "question_type": "inference_query", "evidence_list": [{"url": "https://ex/1", "fact": "evidence"}]}]))
    corpus = MultiHopSharedCorpusBuilder(sub_corpus_path, sub_q_path).build()
    recs, _ = MultiHopRAGDatasetAdapter(sub_q_path).load()

    cfg = AppConfig()
    cfg.generation.model = APPROVED_P6_2_MODEL
    cfg.generation.fallbacks.enabled = False
    cfg.generation.fallbacks.models = []

    # 1. End-to-end usage-only final chunk persisted in records.jsonl
    runner = P62EvaluationRunner(tmp_path / "runs")
    runner.run_over_shared_corpus(
        run_id="r_stream_e2e",
        corpus=corpus,
        records=recs,
        chunk_stream_factory=default_mock_chunk_stream_factory(usage={"prompt_tokens": 90, "completion_tokens": 12, "total_tokens": 102}),
        cfg=cfg,
        rerank=False,
    )
    saved = json.loads((tmp_path / "runs/r_stream_e2e/records.jsonl").read_text().splitlines()[0])
    assert saved["configured_model"] == APPROVED_P6_2_MODEL
    assert saved["effective_model"] == APPROVED_P6_2_MODEL
    assert saved["stream_completed"] is True
    assert saved["token_usage"] == {"prompt_tokens": 90, "completion_tokens": 12, "total_tokens": 102, "usage_source": "provider_reported"}
    assert saved["estimated_input_tokens"] > 0

    # 2. Effective model mismatch fails closed & records FAILED attempt
    async def _wrong_model(_m, _msgs, _p):
        yield {"id": "r1", "model": "openai/gpt-4o", "choices": [{"delta": {"content": "hi"}}]}

    with pytest.raises(SingleModelPolicyError, match="Effective model mismatch"):
        runner.run_over_shared_corpus(run_id="r_mismatch", corpus=corpus, records=recs, chunk_stream_factory=_wrong_model, cfg=cfg, rerank=False)
    att = json.loads((tmp_path / "runs/r_mismatch/attempts.jsonl").read_text().splitlines()[0])
    assert att["status"] == "FAILED"


def test_correction_c_fail_closed_credential_governance() -> None:
    # Empty registry fails closed
    empty_reg = P62CredentialGovernanceRegistry()
    with pytest.raises(CredentialAuthorizationError):
        empty_reg.require_authorized_slot("GROQ-ACCT-01")

    # Partial authorization (3 of 4 True) fails closed
    partial_reg = P62CredentialGovernanceRegistry({
        "GROQ-ACCT-01": CredentialAuthorizationRecord(
            slot_id="GROQ-ACCT-01",
            credential_owner_consent=True,
            account_org_verified=True,
            provider_quota_confirmed=True,
            project_owner_pilot_authorized=False,
            authorization_evidence_ref="doc-1",
        )
    })
    with pytest.raises(CredentialAuthorizationError):
        partial_reg.require_authorized_slot("GROQ-ACCT-01")

    # Full 4-factor authorization with evidence_ref succeeds
    full_reg = P62CredentialGovernanceRegistry({
        "GROQ-ACCT-01": CredentialAuthorizationRecord(
            slot_id="GROQ-ACCT-01",
            credential_owner_consent=True,
            account_org_verified=True,
            provider_quota_confirmed=True,
            project_owner_pilot_authorized=True,
            authorization_evidence_ref="OWNER-SIGN-OFF-001",
        )
    })
    assert full_reg.require_authorized_slot("GROQ-ACCT-01").is_fully_authorized is True


def test_correction_d_exact_pilot_selector() -> None:
    rgb_res = RGBSharedCorpusBuilder().build()
    rgb_recs, _ = RGBDatasetAdapter().load()
    mh_recs, _ = MultiHopRAGDatasetAdapter().load()

    selected, manifest = P62PilotSelector.select(
        rgb_recs,
        mh_recs,
        rgb_query_relevance=rgb_res.query_relevance,
        corpus_sha256=rgb_res.manifest.corpus_sha256,
        seed=20261208,
    )
    assert len(selected) == 40
    assert manifest.total_selected == 40
    assert manifest.per_stratum_counts == {"acl_2024_rgb": 20, "inference_query": 5, "comparison_query": 5, "temporal_query": 5, "null_query": 5}
    assert "rgb:207" in manifest.excluded_conflict_ids
    assert "rgb:208" in manifest.excluded_conflict_ids
    assert "rgb:207" not in manifest.selected_record_ids

    # Insufficient RGB fails explicitly (no partial selection)
    with pytest.raises(PilotSelectionError, match="Insufficient eligible RGB records"):
        P62PilotSelector.select(rgb_recs[:10], mh_recs)

    # Insufficient MultiHop stratum fails explicitly
    no_null = [r for r in mh_recs if r.reference_metadata.get("question_type") != "null_query"]
    with pytest.raises(PilotSelectionError, match="Insufficient MultiHop stratum 'null_query'"):
        P62PilotSelector.select(rgb_recs, no_null)

    # Duplicate ID fails explicitly
    dup_rec = NormalizedBenchmarkRecord(**rgb_recs[0].model_dump())
    with pytest.raises(PilotSelectionError, match="Duplicate RGB record_id"):
        P62PilotSelector.select([rgb_recs[0], dup_rec], mh_recs)


def test_secondary_metrics_distinction_and_aligned_kappa() -> None:
    a1 = AtomicClaimAnnotation(answer_id="a1", query_id="q1", dataset_name="rgb", claim_id="c1", claim_text="F1", annotator_id="ann_A", timestamp="2026-12-08T00:00:00Z", evidence_support=ClaimSupportLabel.SUPPORTED, citation_entailment=ClaimSupportLabel.UNSUPPORTED, citation_relevant=True, citation_ids=[1])
    b1 = AtomicClaimAnnotation(answer_id="a1", query_id="q1", dataset_name="rgb", claim_id="c1", claim_text="F1", annotator_id="ann_B", timestamp="2026-12-08T00:00:00Z", evidence_support=ClaimSupportLabel.SUPPORTED, citation_entailment=ClaimSupportLabel.UNSUPPORTED, citation_relevant=True, citation_ids=[1])
    assert AnnotationValidator.aligned_cohens_kappa([a1, b1], "ann_A", "ann_B") == 1.0

    # Same annotator rejected
    with pytest.raises(AnnotationValidationError):
        AnnotationValidator.aligned_cohens_kappa([a1, b1], "ann_A", "ann_A")

    # Citation precision (citation_relevant=True -> 1.0) vs Citation entailment (UNSUPPORTED -> 0.0)
    m = P62SemanticMetricsCalculator.compute(
        [QueryAnnotation(answer_id="a1", query_id="q1", dataset_name="rgb", annotator_id="ann_A", is_answerable=True, answer_correct=True, completeness_covered=1, completeness_total=1)],
        [a1],
    )
    assert m["citation_precision"]["value"] == 1.0
    assert m["citation_entailment"]["value"] == 0.0

    # Adjudication preserved
    adj = AdjudicationRecord(item_id="c1", annotator_a="ann_A", annotator_b="ann_B", label_a=ClaimSupportLabel.SUPPORTED, label_b=ClaimSupportLabel.UNSUPPORTED, adjudicated_label=ClaimSupportLabel.SUPPORTED, rationale="Confirmed")
    assert adj.adjudicated_label == ClaimSupportLabel.SUPPORTED


def _make_mini_corpus_and_records(tmp_path: Path, count: int = 2) -> tuple[Any, list[NormalizedBenchmarkRecord]]:
    docs = [
        {
            "url": f"https://ex/{i}",
            "title": f"T{i}",
            "source": f"S{i}",
            "category": "tech",
            "published_at": "2026-01-01",
            "body": f"RAGnarok evidence passage {i}.",
        }
        for i in range(1, count + 1)
    ]
    qs = [
        {
            "query": f"What is RAGnarok {i}?",
            "answer": f"Evidence {i}.",
            "question_type": "inference_query",
            "evidence_list": [{"url": f"https://ex/{i}", "fact": f"evidence {i}"}],
        }
        for i in range(1, count + 1)
    ]
    c_path = tmp_path / f"c_{count}.json"
    q_path = tmp_path / f"q_{count}.json"
    c_path.write_text(json.dumps(docs))
    q_path.write_text(json.dumps(qs))
    corpus = MultiHopSharedCorpusBuilder(c_path, q_path).build()
    recs, _ = MultiHopRAGDatasetAdapter(q_path).load()
    return corpus, recs


def test_final_budget_reservation_and_output_cap_runner(tmp_path: Path) -> None:
    corpus, recs = _make_mini_corpus_and_records(tmp_path, count=2)
    cfg = AppConfig()
    cfg.generation.model = APPROVED_P6_2_MODEL
    cfg.generation.fallbacks.enabled = False
    cfg.generation.fallbacks.models = []
    cfg.generation.max_tokens = 900  # larger than budget's 250 cap -> runner must clamp & match

    # 1. Exact input + output reservation & zero/unavailable estimate rejection
    ctrl = P62BudgetController(max_output_tokens_per_record=250, pilot_contingency_tokens=1000)
    with pytest.raises(BudgetExceededError):
        ctrl.check_before_attempt(0)
    with pytest.raises(BudgetExceededError):
        ctrl.check_before_attempt(None)

    res = ctrl.reserve_before_attempt(attempt_id="att_1", estimated_input_tokens=200, max_output_tokens=250)
    assert res.total_reserved_tokens == 450
    assert ctrl.active_reserved_tokens == 450
    assert ctrl.remaining_budget_tokens == 550

    # Multiple attempts cannot oversubscribe cumulative budget
    ctrl.reserve_before_attempt(attempt_id="att_2", estimated_input_tokens=200, max_output_tokens=250)
    assert ctrl.active_reserved_tokens == 900
    with pytest.raises(BudgetExceededError, match="Cumulative budget ceiling"):
        ctrl.reserve_before_attempt(attempt_id="att_3", estimated_input_tokens=100, max_output_tokens=250)

    # 2. Runner rejects when estimated_input + reserved_output > remaining budget (even if input alone would fit!)
    # Typical prompt is ~70-120 tokens; with max_output=250, reservation is ~320-370.
    # Set contingency=200 so input alone (<200) would fit, but input + 250 output (>200) MUST reject BEFORE client call.
    called = 0

    async def _counting_stream(m, msgs, params):
        nonlocal called
        called += 1
        yield {"id": "r1", "model": APPROVED_P6_2_MODEL, "choices": [{"delta": {"content": "ok"}}]}
        yield {"id": "r1", "model": APPROVED_P6_2_MODEL, "choices": [], "usage": {"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90}}

    tight_runner = P62EvaluationRunner(
        tmp_path / "runs_tight",
        budget=P62BudgetController(max_output_tokens_per_record=250, pilot_contingency_tokens=200),
    )
    with pytest.raises(BudgetExceededError, match="Cumulative budget ceiling"):
        tight_runner.run_over_shared_corpus(
            run_id="r_reject",
            corpus=corpus,
            records=recs[:1],
            chunk_stream_factory=_counting_stream,
            cfg=cfg,
            rerank=False,
        )
    assert called == 0

    # 3. Output cap passed to generation request matches reserved output cap
    ok_runner = P62EvaluationRunner(
        tmp_path / "runs_ok",
        budget=P62BudgetController(max_output_tokens_per_record=250, pilot_contingency_tokens=5000),
    )
    ok_runner.run_over_shared_corpus(
        run_id="r_cap",
        corpus=corpus,
        records=recs[:1],
        chunk_stream_factory=_counting_stream,
        cfg=cfg,
        rerank=False,
    )
    saved = json.loads((tmp_path / "runs_ok/r_cap/records.jsonl").read_text().splitlines()[0])
    assert saved["schema_version"] == "1.2.0"
    assert saved["request_params"]["max_tokens"] == 250
    assert saved["reservation"]["reserved_output_tokens"] == 250
    assert saved["reservation"]["total_reserved_tokens"] == saved["estimated_input_tokens"] + 250
    assert saved["reservation"]["accounting_status"] == "RECONCILED_ACTUAL"


def test_final_budget_reconciliation_actual_lower_and_anomaly() -> None:
    ctrl = P62BudgetController(max_output_tokens_per_record=200, pilot_contingency_tokens=1000)

    # 1. Actual usage lower than reservation frees unused allowance
    r1 = ctrl.reserve_before_attempt(attempt_id="att_low", estimated_input_tokens=100, max_output_tokens=200)
    assert r1.total_reserved_tokens == 300
    assert ctrl.remaining_budget_tokens == 700
    rec1 = ctrl.reconcile_attempt(
        attempt_id="att_low",
        prompt_tokens=90,
        completion_tokens=20,
        total_tokens=110,
        estimated_input_tokens=100,
        usage_source="provider_reported",
    )
    assert rec1.accounting_status == "RECONCILED_ACTUAL"
    assert rec1.accounting_source == "actual"
    assert ctrl.actual_cumulative_tokens == 110
    assert ctrl.active_reserved_tokens == 0
    assert ctrl.remaining_budget_tokens == 890

    # Duplicate reconciliation is a no-op
    ctrl.reconcile_attempt(
        attempt_id="att_low",
        prompt_tokens=90,
        completion_tokens=20,
        total_tokens=110,
        estimated_input_tokens=100,
        usage_source="provider_reported",
    )
    assert ctrl.actual_cumulative_tokens == 110

    # 2. Usage greater than reservation surfaces accounting anomaly and handles conservatively
    ctrl.reserve_before_attempt(attempt_id="att_high", estimated_input_tokens=100, max_output_tokens=200)
    rec2 = ctrl.reconcile_attempt(
        attempt_id="att_high",
        prompt_tokens=150,
        completion_tokens=250,
        total_tokens=400,
        estimated_input_tokens=100,
        usage_source="provider_reported",
    )
    assert rec2.accounting_status == "RECONCILED_ANOMALY"
    assert rec2.accounting_source == "conservative_anomaly"
    assert rec2.anomaly_detail is not None and "exceeded reserved allowance" in rec2.anomaly_detail
    assert ctrl.anomalous_usage_attempts == 1
    assert ctrl.actual_cumulative_tokens == 510


def test_final_budget_failure_interruption_and_partial_usage_runner(tmp_path: Path) -> None:
    corpus, recs = _make_mini_corpus_and_records(tmp_path, count=1)
    cfg = AppConfig()
    cfg.generation.model = APPROVED_P6_2_MODEL
    cfg.generation.fallbacks.enabled = False
    cfg.generation.fallbacks.models = []

    # 1. Interrupted stream with NO usage consumes full reservation conservatively (never 0)
    async def _interrupt_no_usage(_m, _msgs, _p):
        yield {"id": "r1", "model": APPROVED_P6_2_MODEL, "choices": [{"delta": {"content": "partial"}}]}
        raise RuntimeError("socket reset")

    runner1 = P62EvaluationRunner(
        tmp_path / "runs_f1",
        budget=P62BudgetController(max_output_tokens_per_record=300, pilot_contingency_tokens=5000),
    )
    with pytest.raises(RuntimeError):
        runner1.run_over_shared_corpus(run_id="r_int", corpus=corpus, records=recs, chunk_stream_factory=_interrupt_no_usage, cfg=cfg, rerank=False)
    att1 = json.loads((tmp_path / "runs_f1/r_int/attempts.jsonl").read_text().splitlines()[0])
    expected_res = att1["reservation"]["total_reserved_tokens"]
    assert att1["status"] == "FAILED"
    assert att1["reservation"]["accounting_status"] == "RECONCILED_CONSERVATIVE_FAILURE"
    assert att1["reservation"]["accounting_source"] == "conservative_reservation"
    assert runner1.budget.conservative_cumulative_tokens == expected_res
    assert runner1.budget.actual_cumulative_tokens == 0

    # 2. Interrupted stream WITH partial usage does NOT treat partial usage as complete
    async def _interrupt_partial_usage(_m, _msgs, _p):
        yield {"id": "r2", "model": APPROVED_P6_2_MODEL, "choices": [{"delta": {"content": "partial"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}}
        raise RuntimeError("mid-stream drop")

    runner2 = P62EvaluationRunner(
        tmp_path / "runs_f2",
        budget=P62BudgetController(max_output_tokens_per_record=300, pilot_contingency_tokens=5000),
    )
    with pytest.raises(RuntimeError):
        runner2.run_over_shared_corpus(run_id="r_part", corpus=corpus, records=recs, chunk_stream_factory=_interrupt_partial_usage, cfg=cfg, rerank=False)
    att2 = json.loads((tmp_path / "runs_f2/r_part/attempts.jsonl").read_text().splitlines()[0])
    assert att2["reservation"]["usage_source"] == "partial"
    assert att2["reservation"]["accounting_status"] == "RECONCILED_CONSERVATIVE_FAILURE"
    assert runner2.budget.conservative_cumulative_tokens == att2["reservation"]["total_reserved_tokens"]

    # 3. Failed attempt with reliable provider usage reconciles using actual usage & duplicate failure does not double-charge
    ctrl = P62BudgetController(max_output_tokens_per_record=300, pilot_contingency_tokens=5000)
    ctrl.reserve_before_attempt(attempt_id="att_fail_actual", estimated_input_tokens=100, max_output_tokens=300)
    rec = ctrl.reconcile_attempt(
        attempt_id="att_fail_actual",
        prompt_tokens=100,
        completion_tokens=40,
        total_tokens=140,
        estimated_input_tokens=100,
        usage_source="provider_reported",
        failed=True,
        failure_reason="post_generation_validation_error",
    )
    assert rec.accounting_status == "RECONCILED_ACTUAL"
    assert rec.completion_state == "FAILED"
    assert ctrl.actual_cumulative_tokens == 140
    assert ctrl.consecutive_errors == 1
    ctrl.reconcile_attempt(
        attempt_id="att_fail_actual",
        prompt_tokens=100,
        completion_tokens=40,
        total_tokens=140,
        estimated_input_tokens=100,
        usage_source="provider_reported",
        failed=True,
        failure_reason="duplicate",
    )
    assert ctrl.actual_cumulative_tokens == 140
    assert ctrl.consecutive_errors == 1


def test_final_budget_recovery_and_retry_integrity_runner(tmp_path: Path) -> None:
    corpus, recs = _make_mini_corpus_and_records(tmp_path, count=2)
    cfg = AppConfig()
    cfg.generation.model = APPROVED_P6_2_MODEL
    cfg.generation.fallbacks.enabled = False
    cfg.generation.fallbacks.models = []

    # 1. Crash/restart with an unresolved reservation in budget_state.json
    run_dir = tmp_path / "runs_rec/r_crash"
    run_dir.mkdir(parents=True)
    pre_ctrl = P62BudgetController(max_output_tokens_per_record=300, pilot_contingency_tokens=600)
    pre_ctrl.reserve_before_attempt(attempt_id="att_crashed", record_id=recs[0].record_id, estimated_input_tokens=200, max_output_tokens=300)
    pre_ctrl.save_state(run_dir / "budget_state.json")

    resumed_runner = P62EvaluationRunner(
        tmp_path / "runs_rec",
        budget=P62BudgetController(max_output_tokens_per_record=300, pilot_contingency_tokens=600),
    )
    # Only 100 tokens remain (600 - 500 active reservation), so new attempt MUST be rejected
    with pytest.raises(BudgetExceededError, match="Cumulative budget ceiling"):
        resumed_runner.run_over_shared_corpus(
            run_id="r_crash",
            corpus=corpus,
            records=recs[:1],
            cfg=cfg,
            rerank=False,
            resume=True,
        )
    assert resumed_runner.budget.active_reserved_tokens == 500
    assert "att_crashed" in resumed_runner.budget.reservations

    # 2. Failed attempt -> retry on resume creates distinct attempt_id & reservation without resetting conservative usage
    async def _fail_once(_m, _msgs, _p):
        raise RuntimeError("transient error")
        yield  # pragma: no cover

    runner_retry = P62EvaluationRunner(
        tmp_path / "runs_retry",
        budget=P62BudgetController(max_output_tokens_per_record=200, pilot_contingency_tokens=5000),
    )
    with pytest.raises(RuntimeError):
        runner_retry.run_over_shared_corpus(run_id="r_retry", corpus=corpus, records=recs[:1], chunk_stream_factory=_fail_once, cfg=cfg, rerank=False)
    cons_after_fail = runner_retry.budget.conservative_cumulative_tokens
    assert cons_after_fail > 0

    # Retry with working stream and resume=True
    runner_retry2 = P62EvaluationRunner(tmp_path / "runs_retry")
    runner_retry2.run_over_shared_corpus(
        run_id="r_retry",
        corpus=corpus,
        records=recs[:1],
        chunk_stream_factory=default_mock_chunk_stream_factory(usage={"prompt_tokens": 70, "completion_tokens": 15, "total_tokens": 85}),
        cfg=cfg,
        rerank=False,
        resume=True,
    )
    atts = [json.loads(line) for line in (tmp_path / "runs_retry/r_retry/attempts.jsonl").read_text().splitlines()]
    assert len(atts) == 2
    assert atts[0]["attempt_id"] != atts[1]["attempt_id"]
    assert atts[0]["status"] == "FAILED"
    assert atts[1]["status"] == "COMPLETED"
    assert runner_retry2.budget.conservative_cumulative_tokens == cons_after_fail
    assert runner_retry2.budget.actual_cumulative_tokens == 85

    # Repeated recovery does not duplicate accounting
    runner_retry3 = P62EvaluationRunner(tmp_path / "runs_retry")
    runner_retry3.run_over_shared_corpus(
        run_id="r_retry",
        corpus=corpus,
        records=recs[:1],
        chunk_stream_factory=default_mock_chunk_stream_factory(usage={"prompt_tokens": 70, "completion_tokens": 15, "total_tokens": 85}),
        cfg=cfg,
        rerank=False,
        resume=True,
    )
    assert runner_retry3.budget.conservative_cumulative_tokens == cons_after_fail
    assert runner_retry3.budget.actual_cumulative_tokens == 85


def test_one_day_180k_ceiling_quota_gate_and_consensus_protocol() -> None:
    ctrl = P62BudgetController()
    assert ctrl.pilot_base_tokens == 115442
    assert ctrl.pilot_contingency_tokens == 180000
    assert ctrl.max_output_tokens_per_record == 1000
    assert ctrl.max_retries_per_record == 1

    with pytest.raises(BudgetExceededError, match="explicitly verified"):
        ctrl.check_provider_quota_headroom(None)
    with pytest.raises(BudgetExceededError, match="Insufficient remaining provider quota"):
        ctrl.check_provider_quota_headroom(179999)
    ctrl.check_provider_quota_headroom(200000)

    # Pre-consensus kappa computed on original independent datasets; consensus & UNRESOLVED preserved separately
    a1 = AtomicClaimAnnotation(answer_id="a1", query_id="q1", dataset_name="rgb", claim_id="c1", claim_text="F1", annotator_id="ann_A", timestamp="2026-12-08T00:00:00Z", evidence_support=ClaimSupportLabel.SUPPORTED, citation_entailment=ClaimSupportLabel.SUPPORTED)
    b1 = AtomicClaimAnnotation(answer_id="a1", query_id="q1", dataset_name="rgb", claim_id="c1", claim_text="F1", annotator_id="ann_B", timestamp="2026-12-08T00:00:00Z", evidence_support=ClaimSupportLabel.UNSUPPORTED, citation_entailment=ClaimSupportLabel.UNSUPPORTED)
    kappa = AnnotationValidator.aligned_cohens_kappa([a1, b1], "ann_A", "ann_B")
    assert kappa == 0.0

    resolved = ConsensusRecord(
        answer_id="a1",
        claim_id="c1",
        annotator_a="ann_A",
        annotator_b="ann_B",
        label_a=ClaimSupportLabel.SUPPORTED,
        label_b=ClaimSupportLabel.UNSUPPORTED,
        consensus_status=ConsensusStatus.RESOLVED_BY_CONSENSUS,
        consensus_label=ClaimSupportLabel.SUPPORTED,
        rationale="Joint review confirmed passage support",
    )
    assert resolved.consensus_label == ClaimSupportLabel.SUPPORTED

    unresolved = ConsensusRecord(
        answer_id="a1",
        claim_id="c2",
        annotator_a="ann_A",
        annotator_b="ann_B",
        label_a=ClaimSupportLabel.PARTIALLY_SUPPORTED,
        label_b=ClaimSupportLabel.UNSUPPORTED,
        consensus_status=ConsensusStatus.UNRESOLVED,
        consensus_label=None,
        rationale="Ambiguous evidence wording",
    )
    assert unresolved.consensus_status == ConsensusStatus.UNRESOLVED
    assert unresolved.consensus_label is None
    with pytest.raises(ValueError, match="UNRESOLVED consensus record"):
        ConsensusRecord(
            answer_id="a1",
            claim_id="c3",
            annotator_a="ann_A",
            annotator_b="ann_B",
            label_a=ClaimSupportLabel.SUPPORTED,
            label_b=ClaimSupportLabel.UNSUPPORTED,
            consensus_status=ConsensusStatus.UNRESOLVED,
            consensus_label=ClaimSupportLabel.SUPPORTED,
        )
