"""
Dimension-Specific Calibration & Uncertainty Handling for RAES.

Keeps PRA, IRA, InRA, and CRA calibrated separately without collapsing
them into a single unified risk score.
"""

from __future__ import annotations

import math
from uuid import UUID

from pydantic import BaseModel, Field

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.evidence.contract import AssessorType
from ragnarok.features.contract import FeatureAvailability


class CalibrationProfile(BaseModel):
    """Per-assessor temperature/bias calibration parameters."""

    version: str = "cal-v1.0"
    assessor_type: AssessorType
    temperature: float = Field(default=1.0, gt=0.0)
    bias: float = 0.0
    missing_uncertainty_penalty: float = Field(default=0.25, ge=0.0, le=1.0)


class CalibratedRisk(BaseModel):
    """Calibrated risk estimate + epistemic uncertainty for a single assessor dimension."""

    assessor_type: AssessorType
    instance_id: UUID
    evidence_id: UUID
    raw_score: float = Field(ge=0.0, le=1.0)
    calibrated_score: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    calibration_version: str
    availability_state: FeatureAvailability
    reason_codes: list[str] = Field(default_factory=list)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    clamped = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(clamped / (1.0 - clamped))


class RiskCalibrator:
    """Applies dimension-specific temperature scaling and missing-data uncertainty propagation."""

    def __init__(self, profiles: dict[AssessorType, CalibrationProfile] | None = None) -> None:
        self.profiles: dict[AssessorType, CalibrationProfile] = profiles or {
            "PRA": CalibrationProfile(assessor_type="PRA", temperature=1.0, bias=0.0),
            "IRA": CalibrationProfile(assessor_type="IRA", temperature=0.85, bias=0.1),
            "InRA": CalibrationProfile(assessor_type="InRA", temperature=0.75, bias=0.0),
            "CRA": CalibrationProfile(assessor_type="CRA", temperature=1.0, bias=0.0),
        }

    def calibrate(self, output: AssessorOutput) -> CalibratedRisk:
        profile = self.profiles.get(
            output.assessor_type,
            CalibrationProfile(assessor_type=output.assessor_type),
        )
        if output.raw_score <= 0.0:
            cal_score = 0.0
        elif output.raw_score >= 1.0:
            cal_score = 1.0
        else:
            cal_score = _sigmoid((_logit(output.raw_score) + profile.bias) / profile.temperature)

        uncertainty = output.uncertainty
        if output.availability_state != "AVAILABLE":
            uncertainty = min(1.0, uncertainty + profile.missing_uncertainty_penalty)

        return CalibratedRisk(
            assessor_type=output.assessor_type,
            instance_id=output.instance_id,
            evidence_id=output.evidence_id,
            raw_score=output.raw_score,
            calibrated_score=round(cal_score, 4),
            uncertainty=round(uncertainty, 4),
            calibration_version=profile.version,
            availability_state=output.availability_state,
            reason_codes=list(output.reason_codes),
        )
