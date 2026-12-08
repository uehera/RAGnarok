"""
Deterministic unit and integration tests for P3.5 calibration profile loading,
provenance verification, Platt transformation, assessor semantics, and security modes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from uuid import uuid4

import pytest

from ragnarok.assessors.cra import ConflictRiskAssessor
from ragnarok.assessors.ira import InstructionRiskAssessor
from ragnarok.calibration.calibrator import (
    load_and_verify_calibration_profile,
)
from ragnarok.context.contract import ExpandedParentContext
from ragnarok.core.config import RaesSecurityMode, load_config, resolve_repo_path
from ragnarok.core.exceptions import RaesUnavailableError
from ragnarok.evidence.contract import EvidenceInstance
from ragnarok.features.extractors import FeatureExtractionPipeline
from ragnarok.policy import EligibilityPolicyConfig, SecurityEligibilityPolicy
from ragnarok.raes.orchestrator import RaesPipeline

J10_REPO = "ProtectAI/deberta-v3-base-prompt-injection-v2"
J10_REV = "90c9989b1a342275dd0d1a95aad283c04e075671"
J10_ONNX_SHA = "610c2e2a71552a1a74ef560199f4c4f62320d6f425016eca56a9a92ed3415b0b"
PROFILE_PATH = resolve_repo_path("data/calibration/cal-v3.0-j10_onnx_fp32-20261207.json")


def test_load_and_verify_p3_5_j10_profile() -> None:
    profile, sha = load_and_verify_calibration_profile(
        PROFILE_PATH,
        expected_model_id=J10_REPO,
        expected_revision=J10_REV,
        expected_backend="onnx_fp32",
        expected_artifact_sha256=J10_ONNX_SHA,
    )
    assert len(sha) == 64
    assert profile.profile_id == "cal-v3.0-j10_onnx_fp32-20261207"
    assert profile.calibration_method == "platt_scaling"
    assert profile.calibration_eligibility_status == "CONDITIONALLY_READY"
    assert profile.transform(0.0) == 0.0
    assert profile.transform(1.0) == 1.0
    mid = profile.transform(0.5)
    # sigmoid((0 + 3.335446) / 5.296518) ~= 0.6524
    assert 0.64 < mid < 0.67


def test_calibration_profile_rejects_mismatches_and_invalid_values(tmp_path: Path) -> None:
    with pytest.raises(RaesUnavailableError, match="not found"):
        load_and_verify_calibration_profile(
            tmp_path / "missing.json",
            expected_model_id=J10_REPO,
            expected_revision=J10_REV,
            expected_backend="onnx_fp32",
        )

    with pytest.raises(RaesUnavailableError, match="model mismatch"):
        load_and_verify_calibration_profile(
            PROFILE_PATH,
            expected_model_id="other/model",
            expected_revision=J10_REV,
            expected_backend="onnx_fp32",
        )

    with pytest.raises(RaesUnavailableError, match="revision mismatch"):
        load_and_verify_calibration_profile(
            PROFILE_PATH,
            expected_model_id=J10_REPO,
            expected_revision="0" * 40,
            expected_backend="onnx_fp32",
        )

    with pytest.raises(RaesUnavailableError, match="backend mismatch"):
        load_and_verify_calibration_profile(
            PROFILE_PATH,
            expected_model_id=J10_REPO,
            expected_revision=J10_REV,
            expected_backend="onnx_int8",
        )

    with pytest.raises(RaesUnavailableError, match="artifact hash mismatch"):
        load_and_verify_calibration_profile(
            PROFILE_PATH,
            expected_model_id=J10_REPO,
            expected_revision=J10_REV,
            expected_backend="onnx_fp32",
            expected_artifact_sha256="f" * 64,
        )

    bad_data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    bad_data["fitted_parameters"]["temperature"] = 0.0
    bad_file = tmp_path / "bad_temp.json"
    bad_file.write_text(json.dumps(bad_data), encoding="utf-8")
    with pytest.raises(RaesUnavailableError, match="temperature must be > 0"):
        load_and_verify_calibration_profile(
            bad_file,
            expected_model_id=J10_REPO,
            expected_revision=J10_REV,
            expected_backend="onnx_fp32",
        )

    profile, _ = load_and_verify_calibration_profile(
        PROFILE_PATH,
        expected_model_id=J10_REPO,
        expected_revision=J10_REV,
        expected_backend="onnx_fp32",
    )
    for bad_score in (math.nan, math.inf, -0.1, 1.1):
        with pytest.raises(ValueError):
            profile.transform(bad_score)


def test_calibrated_j10_integration_preserves_ira_cra_and_security_modes() -> None:
    profile, _ = load_and_verify_calibration_profile(
        PROFILE_PATH,
        expected_model_id=J10_REPO,
        expected_revision=J10_REV,
        expected_backend="onnx_fp32",
        expected_artifact_sha256=J10_ONNX_SHA,
    )

    class _MockInj:
        def __init__(self, val: float) -> None:
            self.val = val

        def predict_injection_score(self, _text: str) -> float:
            return self.val

    fe = FeatureExtractionPipeline(
        injection_classifier=_MockInj(0.5),
        j10_calibration_profile=profile,
    )
    inst = EvidenceInstance(
        query_id=uuid4(),
        evidence_id=uuid4(),
        content_version=1,
        normalized_passage_hash="h",
        retrieval_rank=1,
    )
    bundle = fe.extract(instance=inst, content="Benign scientific abstract.")
    assert bundle.instruction["J10"].availability == "AVAILABLE"
    assert bundle.instruction["J10"].evidence_ref == f"deberta_injection_score:{profile.profile_id}"
    assert abs(bundle.instruction["J10"].value - profile.transform(0.5)) < 1e-6

    ira_out = InstructionRiskAssessor().assess(bundle)
    assert ira_out.availability_state == "AVAILABLE"
    assert abs(ira_out.raw_score - round(profile.transform(0.5), 4)) <= 1e-4

    # Non-finite J10 output transitions to DEGRADED (no benign 0.0)
    fe_nan = FeatureExtractionPipeline(
        injection_classifier=_MockInj(math.nan),
        j10_calibration_profile=profile,
    )
    nan_bundle = fe_nan.extract(instance=inst, content="Benign text.")
    assert nan_bundle.instruction["J10"].availability == "DEGRADED"
    assert nan_bundle.instruction["J10"].value == 0.5

    # CRA semantics unchanged
    cra_out = ConflictRiskAssessor().assess(bundle)
    assert cra_out.availability_state == "DEGRADED"

    # Security modes & production activation gate preserved
    for mode in (
        RaesSecurityMode.NORMAL,
        RaesSecurityMode.RESTRICTED,
        RaesSecurityMode.FAIL_CLOSED,
    ):
        pipe = RaesPipeline(
            feature_pipeline=fe,
            policy=SecurityEligibilityPolicy(EligibilityPolicyConfig(security_mode=mode)),
        )
        res = pipe.run(
            query="What is DuckDB?",
            expanded_parents=[
                ExpandedParentContext(
                    parent_chunk_id=uuid4(),
                    document_id=uuid4(),
                    parent_index=0,
                    content="DuckDB is an analytical database.",
                    best_child_rank=1,
                )
            ],
            max_tokens=500,
        )
        assert res.gateway_bundle.raes_verified is True

    default_cfg = load_config()
    assert default_cfg.raes.models.j10.enabled is False
    assert default_cfg.raes.models.c09.enabled is False
    assert default_cfg.raes.models.production_activation_gate_passed is False
