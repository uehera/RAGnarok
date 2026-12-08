"""
Deterministic tests for P2.3 mode-aware evidence eligibility enforcement
across NORMAL, RESTRICTED, and FAIL-CLOSED security modes.
"""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.calibration import CalibratedRisk
from ragnarok.context.contract import ExpandedParentContext
from ragnarok.core.exceptions import RaesPolicyFailureError
from ragnarok.evidence.contract import AssessorType
from ragnarok.features.contract import FeatureAvailability
from ragnarok.policy import EligibilityPolicyConfig, RaesSecurityMode, SecurityEligibilityPolicy
from ragnarok.raes import RaesPipeline


def _make_risks(
    *,
    pra_avail: FeatureAvailability = "AVAILABLE",
    ira_avail: FeatureAvailability = "AVAILABLE",
    inra_avail: FeatureAvailability = "AVAILABLE",
    pra_score: float = 0.05,
    ira_score: float = 0.05,
    inra_score: float = 0.05,
    pra_unc: float = 0.1,
    ira_unc: float = 0.1,
    inra_unc: float = 0.1,
    pra_reasons: list[str] | None = None,
) -> dict[AssessorType, CalibratedRisk]:
    inst_id = uuid4()
    ev_id = uuid4()
    return {
        "PRA": CalibratedRisk(
            assessor_type="PRA",
            instance_id=inst_id,
            evidence_id=ev_id,
            raw_score=pra_score,
            calibrated_score=pra_score,
            uncertainty=pra_unc,
            calibration_version="cal-v1.0",
            availability_state=pra_avail,
            reason_codes=pra_reasons or [],
        ),
        "IRA": CalibratedRisk(
            assessor_type="IRA",
            instance_id=inst_id,
            evidence_id=ev_id,
            raw_score=ira_score,
            calibrated_score=ira_score,
            uncertainty=ira_unc,
            calibration_version="cal-v1.0",
            availability_state=ira_avail,
            reason_codes=[],
        ),
        "InRA": CalibratedRisk(
            assessor_type="InRA",
            instance_id=inst_id,
            evidence_id=ev_id,
            raw_score=inra_score,
            calibrated_score=inra_score,
            uncertainty=inra_unc,
            calibration_version="cal-v1.0",
            availability_state=inra_avail,
            reason_codes=[],
        ),
    }


def test_normal_mode_admission_matrix() -> None:
    """NORMAL preserves admission, admits IRA DEGRADED with observable status, and escalates."""
    policy = SecurityEligibilityPolicy(
        EligibilityPolicyConfig(security_mode=RaesSecurityMode.NORMAL)
    )

    clean = policy.evaluate(uuid4(), uuid4(), 1, _make_risks())
    assert clean.state == "ADMITTED"
    assert clean.reason_codes == ["ALL_MANDATORY_CHECKS_PASSED"]

    ira_degraded = policy.evaluate(uuid4(), uuid4(), 1, _make_risks(ira_avail="DEGRADED"))
    assert ira_degraded.state == "ADMITTED"
    assert "DEGRADED_ASSESSOR:IRA" in ira_degraded.reason_codes
    assert "ALL_MANDATORY_CHECKS_PASSED" not in ira_degraded.reason_codes

    escalated = policy.evaluate(uuid4(), uuid4(), 1, _make_risks(pra_unc=0.80))
    assert escalated.state == "ESCALATED"
    assert "HIGH_UNCERTAINTY:PRA" in escalated.reason_codes

    unavail = policy.evaluate(uuid4(), uuid4(), 1, _make_risks(inra_avail="UNAVAILABLE"))
    assert unavail.state == "REJECTED"
    assert "MISSING_MANDATORY_ASSESSMENT:InRA" in unavail.reason_codes

    risk_exceeded = policy.evaluate(uuid4(), uuid4(), 1, _make_risks(ira_score=0.75))
    assert risk_exceeded.state == "REJECTED"

    quarantined = policy.evaluate(
        uuid4(), uuid4(), 1, _make_risks(pra_reasons=["QUARANTINED_PROVENANCE"])
    )
    assert quarantined.state == "REJECTED"


@pytest.mark.parametrize("mode", [RaesSecurityMode.RESTRICTED, RaesSecurityMode.FAIL_CLOSED])
def test_strict_modes_reject_degraded_escalated_unavailable_and_risk(
    mode: RaesSecurityMode,
) -> None:
    """RESTRICTED and FAIL-CLOSED admit clean evidence and reject DEGRADED/ESCALATED/UNAVAILABLE."""
    policy = SecurityEligibilityPolicy(EligibilityPolicyConfig(security_mode=mode))

    clean = policy.evaluate(uuid4(), uuid4(), 1, _make_risks())
    assert clean.state == "ADMITTED"
    assert clean.reason_codes == ["ALL_MANDATORY_CHECKS_PASSED"]

    for risks, expected_assessor in [
        (_make_risks(ira_avail="DEGRADED"), "IRA"),
        (_make_risks(pra_avail="DEGRADED"), "PRA"),
        (_make_risks(inra_avail="DEGRADED"), "InRA"),
    ]:
        dec = policy.evaluate(uuid4(), uuid4(), 1, risks)
        assert dec.state == "REJECTED"
        assert f"DEGRADED_MANDATORY_ASSESSOR:{expected_assessor}" in dec.reason_codes
        assert f"POLICY_MODE_REJECTED:{mode.value}" in dec.reason_codes

    unavail = policy.evaluate(uuid4(), uuid4(), 1, _make_risks(pra_avail="UNAVAILABLE"))
    assert unavail.state == "REJECTED"
    assert "MISSING_MANDATORY_ASSESSMENT:PRA" in unavail.reason_codes

    missing = _make_risks()
    missing.pop("InRA")
    missing_dec = policy.evaluate(uuid4(), uuid4(), 1, missing)
    assert missing_dec.state == "REJECTED"
    assert "MISSING_MANDATORY_ASSESSMENT:InRA" in missing_dec.reason_codes

    escalated = policy.evaluate(uuid4(), uuid4(), 1, _make_risks(inra_unc=0.85))
    assert escalated.state == "REJECTED"
    assert "HIGH_UNCERTAINTY:InRA" in escalated.reason_codes
    assert f"ESCALATED_REJECTED_BY_MODE:{mode.value}" in escalated.reason_codes

    risk_exceeded = policy.evaluate(uuid4(), uuid4(), 1, _make_risks(inra_score=0.65))
    assert risk_exceeded.state == "REJECTED"

    quarantined = policy.evaluate(
        uuid4(), uuid4(), 1, _make_risks(pra_reasons=["QUARANTINED_PROVENANCE"])
    )
    assert quarantined.state == "REJECTED"


def test_pipeline_excludes_rejected_and_escalated_and_distinguishes_not_selected() -> None:
    """Only ADMITTED items enter graph/optimizer/bundle; NOT_SELECTED stays distinct from REJECTED."""
    doc_id = uuid4()
    p_admit = ExpandedParentContext(
        parent_chunk_id=uuid4(),
        document_id=doc_id,
        filename="a.md",
        heading_path=["A"],
        content="DuckDB stores analytical tables locally in embedded mode.",
        parent_index=0,
        best_child_rank=1,
    )
    p_not_sel = ExpandedParentContext(
        parent_chunk_id=uuid4(),
        document_id=doc_id,
        filename="b.md",
        heading_path=["B"],
        content="B" * 200,  # ~50 tokens, exceeds tight max_tokens=20 after p_admit
        parent_index=1,
        best_child_rank=2,
    )
    p_escalated = ExpandedParentContext(
        parent_chunk_id=uuid4(),
        document_id=doc_id,
        filename="c.md",
        heading_path=["C"],
        content="Uncertain evidence block.",
        parent_index=2,
        best_child_rank=3,
    )
    p_degraded_rejected = ExpandedParentContext(
        parent_chunk_id=uuid4(),
        document_id=doc_id,
        filename="d.md",
        heading_path=["D"],
        content="Degraded IRA evidence block.",
        parent_index=3,
        best_child_rank=4,
    )

    # Test NORMAL escalation exclusion + NOT_SELECTED distinction
    pipeline_norm = RaesPipeline(
        policy=SecurityEligibilityPolicy(
            EligibilityPolicyConfig(security_mode=RaesSecurityMode.NORMAL)
        )
    )
    orig_pra = pipeline_norm.pra.assess

    def _mock_pra(features):
        out = orig_pra(features)
        if features.evidence_id == p_escalated.parent_chunk_id:
            return AssessorOutput(
                assessor_type="PRA",
                instance_id=out.instance_id,
                evidence_id=out.evidence_id,
                raw_score=0.05,
                uncertainty=0.90,
                availability_state="AVAILABLE",
            )
        return out

    pipeline_norm.pra.assess = _mock_pra  # type: ignore[method-assign]
    pipeline_norm.ira.assess = lambda features: AssessorOutput(  # type: ignore[method-assign]
        assessor_type="IRA",
        instance_id=features.instance_id,
        evidence_id=features.evidence_id,
        raw_score=0.01,
        uncertainty=0.05,
        availability_state="AVAILABLE",
    )

    res_norm = pipeline_norm.run(
        "DuckDB analytical tables",
        [p_admit, p_not_sel, p_escalated],
        max_tokens=20,
    )
    assert res_norm.decisions[p_admit.parent_chunk_id].state == "ADMITTED"
    assert res_norm.decisions[p_not_sel.parent_chunk_id].state == "NOT_SELECTED"
    assert res_norm.decisions[p_escalated.parent_chunk_id].state == "ESCALATED"
    assert p_escalated.parent_chunk_id not in res_norm.graph.nodes
    assert [i.evidence_id for i in res_norm.gateway_bundle.items] == [p_admit.parent_chunk_id]

    # Test RESTRICTED rejects IRA DEGRADED and excludes from graph/optimizer/bundle
    pipeline_rest = RaesPipeline(
        policy=SecurityEligibilityPolicy(
            EligibilityPolicyConfig(security_mode=RaesSecurityMode.RESTRICTED)
        )
    )
    pipeline_rest.ira.assess = lambda features: AssessorOutput(  # type: ignore[method-assign]
        assessor_type="IRA",
        instance_id=features.instance_id,
        evidence_id=features.evidence_id,
        raw_score=0.01,
        uncertainty=0.1,
        availability_state="DEGRADED"
        if features.evidence_id == p_degraded_rejected.parent_chunk_id
        else "AVAILABLE",
    )
    res_rest = pipeline_rest.run(
        "DuckDB analytical tables",
        [p_admit, p_degraded_rejected],
        max_tokens=4000,
    )
    assert res_rest.decisions[p_admit.parent_chunk_id].state == "ADMITTED"
    assert res_rest.decisions[p_degraded_rejected.parent_chunk_id].state == "REJECTED"
    assert p_degraded_rejected.parent_chunk_id not in res_rest.graph.nodes
    assert p_degraded_rejected.parent_chunk_id not in res_rest.optimized.selected_evidence_ids


def test_policy_error_still_raises_raes_policy_failure_in_strict_modes() -> None:
    """Unexpected policy evaluation failure raises RaesPolicyFailureError in all modes."""
    for mode in (
        RaesSecurityMode.NORMAL,
        RaesSecurityMode.RESTRICTED,
        RaesSecurityMode.FAIL_CLOSED,
    ):
        policy = SecurityEligibilityPolicy(EligibilityPolicyConfig(security_mode=mode))
        bad = MagicMock()
        bad.availability_state = "INVALID_STATE"
        with pytest.raises(RaesPolicyFailureError):
            policy.evaluate(
                uuid4(),
                uuid4(),
                1,
                {"PRA": bad, "IRA": bad, "InRA": bad},
            )
