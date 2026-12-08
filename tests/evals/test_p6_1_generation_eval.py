"""Offline validation suite for P6.1 Generation Evaluation Infrastructure (with real retrieval)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragnarok.core.config import AppConfig, RaesSecurityMode
from ragnarok.evals.generation_eval import (
    CheckpointIntegrityError,
    DuplicateAttemptError,
    ExecutionStatus,
    GenerationEvaluationOrchestrator,
    MockGenerationClient,
    MultiHopRAGDatasetAdapter,
    RagnarokPipelineAdapter,
    RGBDatasetAdapter,
    assert_offline_safeguards,
)


@pytest.fixture(autouse=True)
def _forbid_prod_db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGNAROK_FORBID_PROD_DB", "1")


def test_dataset_adapters_real_files_and_validation(tmp_path: Path) -> None:
    rgb_recs, rgb_rep = RGBDatasetAdapter().load(limit=10)
    assert rgb_rep.valid_records == 10
    assert rgb_rep.duplicate_records == 0
    assert rgb_rep.malformed_records == 0
    assert rgb_recs[0].record_id == "rgb:0"

    mh_recs, mh_rep = MultiHopRAGDatasetAdapter().load(limit=10)
    assert mh_rep.valid_records == 10
    assert mh_rep.duplicate_records == 0
    assert mh_rep.malformed_records == 0
    assert mh_recs[0].record_id.startswith("multihop:0:")

    bad_rgb = tmp_path / "bad_rgb.json"
    bad_rgb.write_text(
        "\n".join([
            json.dumps({"id": 1, "query": "Q1?", "answer": ["A1"], "positive": ["P1"], "negative": []}),
            json.dumps({"id": 1, "query": "Q1 dup?", "answer": ["A1"], "positive": [], "negative": []}),
            "{bad_json",
            json.dumps({"id": 2, "query": "", "answer": [], "positive": [], "negative": []}),
        ]),
        encoding="utf-8",
    )
    recs, rep = RGBDatasetAdapter(bad_rgb).load()
    assert len(recs) == 1
    assert rep.duplicate_records == 1
    assert rep.malformed_records == 2


def test_real_hybrid_rerank_retrieval_and_capture(tmp_path: Path) -> None:
    recs, rep = MultiHopRAGDatasetAdapter().load(limit=2)
    orch = GenerationEvaluationOrchestrator(
        tmp_path / "runs",
        pipeline_adapter=RagnarokPipelineAdapter(strategy="hybrid", rerank=True),
    )
    manifest = orch.execute_run(
        run_id="p6_1_real_hybrid_rerank",
        records=recs,
        mock_client=MockGenerationClient(),
        dataset_report=rep,
    )
    assert manifest["status"] == ExecutionStatus.COMPLETED.value
    assert manifest["completed_records"] == 2
    assert orch.verify_run_integrity("p6_1_real_hybrid_rerank")

    saved = [json.loads(line) for line in (tmp_path / "runs/p6_1_real_hybrid_rerank/records.jsonl").read_text().splitlines() if line.strip()]
    assert len(saved) == 2
    r0 = saved[0]
    assert r0["retrieval"]["strategy"] == "hybrid"
    assert r0["retrieval"]["rerank_enabled"] is True
    assert r0["retrieval"]["timings_ms"]["retrieval_ms"] >= 0.0
    cands = r0["retrieval"]["candidates"]
    assert len(cands) > 0
    c0 = cands[0]
    assert c0["fusion_rank"] is not None
    assert c0["fusion_score"] is not None
    assert c0["rerank_rank"] is not None
    assert c0["rerank_score"] is not None
    assert (c0["bm25_rank"] is not None) or (c0["dense_rank"] is not None)
    assert len(r0["retrieval"]["parent_child_expansion"]) > 0
    assert len(r0["raes"]["assessments"]) > 0
    assert len(r0["raes"]["selected_evidence_ids"]) > 0
    assert r0["provider"]["live_inference_enabled"] is False
    assert r0["execution_mode"] == "MOCKED"
    assert r0["token_usage"] is None
    assert len(r0["citations"]["valid_citations"]) == 1


def test_null_rerank_fields_when_rerank_disabled(tmp_path: Path) -> None:
    recs, rep = MultiHopRAGDatasetAdapter().load(limit=1)
    orch = GenerationEvaluationOrchestrator(
        tmp_path / "runs",
        pipeline_adapter=RagnarokPipelineAdapter(strategy="hybrid", rerank=False),
    )
    orch.execute_run(
        run_id="p6_1_no_rerank",
        records=recs,
        mock_client=MockGenerationClient(),
        dataset_report=rep,
    )
    r0 = json.loads((tmp_path / "runs/p6_1_no_rerank/records.jsonl").read_text().splitlines()[0])
    c0 = r0["retrieval"]["candidates"][0]
    assert c0["fusion_rank"] is not None
    assert c0["rerank_rank"] is None
    assert c0["rerank_score"] is None


def test_mock_failure_modes_and_streaming(tmp_path: Path) -> None:
    recs, rep = MultiHopRAGDatasetAdapter().load(limit=1)
    orch = GenerationEvaluationOrchestrator(
        tmp_path / "runs",
        pipeline_adapter=RagnarokPipelineAdapter(strategy="hybrid", rerank=False),
    )

    m_stream = orch.execute_run(
        run_id="p6_1_stream_ok",
        records=recs,
        mock_client=MockGenerationClient(),
        dataset_report=rep,
        stream=True,
    )
    assert m_stream["completed_records"] == 1

    orch.execute_run(
        run_id="p6_1_invalid_cit",
        records=recs,
        mock_client=MockGenerationClient(fail_mode="invalid_citation"),
        dataset_report=rep,
    )
    ic_rec = json.loads((tmp_path / "runs/p6_1_invalid_cit/records.jsonl").read_text().splitlines()[0])
    assert ic_rec["citations"]["ghost_citations"] == [99]

    for mode in ["timeout", "exception", "stream_interrupt"]:
        rid = f"p6_1_fail_{mode}"
        m = orch.execute_run(
            run_id=rid,
            records=recs,
            mock_client=MockGenerationClient(fail_mode=mode),
            dataset_report=rep,
            stream=(mode == "stream_interrupt"),
        )
        assert m["failed_attempts_this_invocation"] == 1
        errs = [json.loads(line) for line in (tmp_path / f"runs/{rid}/errors.jsonl").read_text().splitlines() if line.strip()]
        assert len(errs) == 1
        assert errs[0]["resumable"] is True


def test_checkpoint_recovery_duplicate_and_tamper(tmp_path: Path) -> None:
    recs, rep = MultiHopRAGDatasetAdapter().load(limit=3)
    orch = GenerationEvaluationOrchestrator(
        tmp_path / "runs",
        pipeline_adapter=RagnarokPipelineAdapter(strategy="hybrid", rerank=False),
    )

    m1 = orch.execute_run(run_id="p6_1_resume", records=recs, mock_client=MockGenerationClient(), dataset_report=rep, interrupt_after=1)
    assert m1["status"] == ExecutionStatus.INTERRUPTED.value
    assert m1["completed_records"] == 1

    m2 = orch.execute_run(run_id="p6_1_resume", records=recs, mock_client=MockGenerationClient(), dataset_report=rep, resume=True)
    assert m2["status"] == ExecutionStatus.COMPLETED.value
    assert m2["completed_records"] == 3
    assert m2["skipped_already_completed"] == 1
    assert orch.verify_run_integrity("p6_1_resume")

    rec_file = tmp_path / "runs/p6_1_resume/records.jsonl"
    rec_file.write_text(rec_file.read_text() + '{"tamper": true}\n', encoding="utf-8")
    assert orch.verify_run_integrity("p6_1_resume") is False

    ckpt = tmp_path / "runs/p6_1_resume/checkpoints.json"
    ckpt.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError):
        orch.execute_run(run_id="p6_1_resume", records=recs, mock_client=MockGenerationClient(), dataset_report=rep, resume=True)

    orch.execute_run(run_id="p6_1_dup", records=recs[:1], mock_client=MockGenerationClient(), dataset_report=rep, explicit_attempt_id="att_fixed_1")
    with pytest.raises(DuplicateAttemptError):
        orch.execute_run(run_id="p6_1_dup", records=recs[1:2], mock_client=MockGenerationClient(), dataset_report=rep, explicit_attempt_id="att_fixed_1")


def test_safety_guards_block_live_inference_and_unsafe_flags() -> None:
    cfg = AppConfig()
    cfg.raes.models.j10.enabled = False
    cfg.raes.models.c09.enabled = False
    cfg.raes.models.production_activation_gate_passed = False
    cfg.raes.allow_fallback_on_error = False

    with pytest.raises(RuntimeError, match="Live external LLM inference is disabled"):
        assert_offline_safeguards(cfg, live_inference_enabled=True)

    for mode in (RaesSecurityMode.NORMAL, RaesSecurityMode.RESTRICTED, RaesSecurityMode.FAIL_CLOSED):
        adapter = RagnarokPipelineAdapter(security_mode=mode)
        assert adapter.security_mode == mode
