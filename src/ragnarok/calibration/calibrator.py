"""
Dimension-Specific Calibration & Uncertainty Handling for RAES.

Keeps PRA, IRA, InRA, and CRA calibrated separately without collapsing
them into a single unified risk score.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.core.exceptions import RaesUnavailableError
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


class VersionedCalibrationProfile(BaseModel):
    """Strict provenance-verified P3.5 calibration profile for a specific model/backend."""

    profile_schema_version: str
    profile_id: str
    assessor_id: str
    model_identifier: str
    model_revision: str
    backend: str
    model_artifact_sha256: str
    calibration_dataset_id: str
    calibration_dataset_sha256: str
    calibration_method: str
    fitted_parameters: dict[str, float]
    class_mapping: dict[str, str]
    calibration_eligibility_status: str

    @field_validator("fitted_parameters")
    @classmethod
    def _validate_finite_params(cls, value: dict[str, float]) -> dict[str, float]:
        if "temperature" not in value or "bias" not in value:
            raise ValueError("fitted_parameters must include 'temperature' and 'bias'")
        for k, v in value.items():
            if not math.isfinite(float(v)):
                raise ValueError(f"Non-finite calibration parameter '{k}': {v!r}")
        if float(value["temperature"]) <= 0.0:
            raise ValueError("calibration temperature must be > 0")
        return {k: float(v) for k, v in value.items()}

    def transform(self, raw_score: float) -> float:
        """Apply validated Platt/temperature scaling to a finite [0.0, 1.0] probability."""
        if not math.isfinite(raw_score) or raw_score < 0.0 or raw_score > 1.0:
            raise ValueError(f"raw_score must be finite and in [0.0, 1.0], got {raw_score!r}")
        if raw_score <= 0.0:
            return 0.0
        if raw_score >= 1.0:
            return 1.0
        temp = self.fitted_parameters["temperature"]
        bias = self.fitted_parameters["bias"]
        return float(_sigmoid((_logit(raw_score) + bias) / temp))


def load_and_verify_calibration_profile(
    profile_path: Path,
    *,
    expected_model_id: str,
    expected_revision: str,
    expected_backend: str,
    expected_artifact_sha256: str | None = None,
) -> tuple[VersionedCalibrationProfile, str]:
    """
    Load and strictly verify a versioned calibration profile against model identity,
    exact commit revision, backend, and artifact SHA-256. Fail-closed on mismatch.
    """
    if not profile_path.exists():
        raise RaesUnavailableError(f"Calibration profile not found: {profile_path}")
    raw_bytes = profile_path.read_bytes()
    profile_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data: dict[str, Any] = json.loads(raw_bytes.decode("utf-8"))
        profile = VersionedCalibrationProfile.model_validate(data)
    except Exception as exc:
        raise RaesUnavailableError(f"Invalid calibration profile at {profile_path}: {exc}") from exc

    if profile.model_identifier != expected_model_id:
        raise RaesUnavailableError(
            f"Calibration profile model mismatch: {profile.model_identifier!r} != {expected_model_id!r}"
        )
    if profile.model_revision != expected_revision:
        raise RaesUnavailableError(
            f"Calibration profile revision mismatch: {profile.model_revision!r} != {expected_revision!r}"
        )
    if profile.backend != expected_backend:
        raise RaesUnavailableError(
            f"Calibration profile backend mismatch: {profile.backend!r} != {expected_backend!r}"
        )
    if (
        expected_artifact_sha256 is not None
        and profile.model_artifact_sha256 != expected_artifact_sha256
    ):
        raise RaesUnavailableError(
            f"Calibration profile artifact hash mismatch: {profile.model_artifact_sha256!r} != {expected_artifact_sha256!r}"
        )
    return profile, profile_sha256


class RiskCalibrator:
    """Applies dimension-specific temperature scaling and missing-data uncertainty propagation."""

    def __init__(
        self,
        profiles: dict[AssessorType, CalibrationProfile] | None = None,
        calibration_profile: Any | None = None,
    ) -> None:
        self.profiles: dict[AssessorType, CalibrationProfile] = profiles or {
            "PRA": CalibrationProfile(assessor_type="PRA", temperature=1.0, bias=0.0),
            "IRA": CalibrationProfile(assessor_type="IRA", temperature=0.85, bias=0.1),
            "InRA": CalibrationProfile(assessor_type="InRA", temperature=0.75, bias=0.0),
            "CRA": CalibrationProfile(assessor_type="CRA", temperature=1.0, bias=0.0),
        }
        self.calibration_profile = calibration_profile

    def calibrate(self, output: AssessorOutput) -> CalibratedRisk:
        profile = self.profiles.get(
            output.assessor_type,
            CalibrationProfile(assessor_type=output.assessor_type),
        )
        temp = profile.temperature
        bias = profile.bias
        cal_ver = profile.version
        vp = getattr(self, "calibration_profile", None)
        if vp is not None:
            vp_assessor = getattr(vp, "assessor_id", None) if not isinstance(vp, dict) else vp.get("assessor_id")
            if vp_assessor is None or vp_assessor == output.assessor_type:
                fp = getattr(vp, "fitted_parameters", None) if not isinstance(vp, dict) else vp.get("fitted_parameters")
                if isinstance(fp, dict) and "temperature" in fp and "bias" in fp:
                    temp = float(fp["temperature"])
                    bias = float(fp["bias"])
                    pid = getattr(vp, "profile_id", None) if not isinstance(vp, dict) else vp.get("profile_id") or vp.get("id")
                    if pid:
                        cal_ver = str(pid)
        if output.raw_score <= 0.0:
            cal_score = 0.0
        elif output.raw_score >= 1.0:
            cal_score = 1.0
        else:
            cal_score = _sigmoid((_logit(output.raw_score) + bias) / temp)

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
            calibration_version=cal_ver,
            availability_state=output.availability_state,
            reason_codes=list(output.reason_codes),
        )
