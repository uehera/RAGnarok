"""
Security Eligibility Policy Engine for RAES.

Separately evaluates calibrated risk dimensions (PRA, IRA, InRA) with fail-closed
handling of missing mandatory assessments and explicit ADMITTED / REJECTED / ESCALATED
/ NOT_SELECTED states.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

from ragnarok.calibration.calibrator import CalibratedRisk
from ragnarok.evidence.contract import AssessorType, EligibilityDecisionRecord, EligibilityState


class EligibilityPolicyConfig(BaseModel):
    """Thresholds and mandatory assessor policy for Security Eligibility."""

    max_pra_risk: float = Field(default=0.85, ge=0.0, le=1.0)
    max_ira_risk: float = Field(default=0.50, ge=0.0, le=1.0)
    max_inra_risk: float = Field(default=0.50, ge=0.0, le=1.0)
    escalate_uncertainty_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    mandatory_assessors: tuple[AssessorType, ...] = ("PRA", "IRA", "InRA")
    disabled_assessors: tuple[AssessorType, ...] = ()

    @classmethod
    def for_ablation(
        cls,
        *,
        disable_pra: bool = False,
        disable_inra: bool = False,
        disable_ira: bool = False,
    ) -> EligibilityPolicyConfig:
        """Create an explicit experimental policy config preserving fail-closed checks for active assessors."""
        disabled: list[AssessorType] = []
        if disable_pra:
            disabled.append("PRA")
        if disable_inra:
            disabled.append("InRA")
        if disable_ira:
            disabled.append("IRA")
        return cls(disabled_assessors=tuple(disabled))


class SecurityEligibilityPolicy:
    """Deterministic fail-closed policy evaluating calibrated risk estimates."""

    def __init__(self, config: EligibilityPolicyConfig | None = None) -> None:
        self.config = config or EligibilityPolicyConfig()

    def evaluate(
        self,
        instance_id: UUID,
        evidence_id: UUID,
        content_version: int,
        calibrated_risks: dict[AssessorType, CalibratedRisk],
    ) -> EligibilityDecisionRecord:
        disabled_set = set(self.config.disabled_assessors)
        active_mandatory: list[AssessorType] = [
            a for a in self.config.mandatory_assessors if a not in disabled_set
        ]
        missing = [
            a
            for a in active_mandatory
            if a not in calibrated_risks or calibrated_risks[a].availability_state == "UNAVAILABLE"
        ]
        if missing:
            return EligibilityDecisionRecord(
                instance_id=instance_id,
                evidence_id=evidence_id,
                content_version=content_version,
                state="REJECTED",
                reason_codes=[f"MISSING_MANDATORY_ASSESSMENT:{m}" for m in missing],
                mandatory_assessments_present=False,
            )

        reasons: list[str] = [
            f"EXPERIMENTAL_DISABLED_ASSESSOR:{a}" for a in self.config.disabled_assessors
        ]
        rejected = False
        escalated = False

        if "InRA" not in disabled_set and "InRA" in calibrated_risks:
            inra = calibrated_risks["InRA"]
            if inra.calibrated_score >= self.config.max_inra_risk:
                rejected = True
                reasons.extend(inra.reason_codes or ["INRA_THRESHOLD_EXCEEDED"])

        if "IRA" not in disabled_set and "IRA" in calibrated_risks:
            ira = calibrated_risks["IRA"]
            if ira.calibrated_score >= self.config.max_ira_risk:
                rejected = True
                reasons.extend(ira.reason_codes or ["IRA_THRESHOLD_EXCEEDED"])

        if "PRA" not in disabled_set and "PRA" in calibrated_risks:
            pra = calibrated_risks["PRA"]
            if (
                pra.calibrated_score >= self.config.max_pra_risk
                or "QUARANTINED_PROVENANCE" in pra.reason_codes
            ):
                rejected = True
                reasons.extend(pra.reason_codes or ["PRA_THRESHOLD_EXCEEDED"])

        if not rejected:
            for a in active_mandatory:
                risk = calibrated_risks[a]
                if risk.uncertainty >= self.config.escalate_uncertainty_threshold:
                    escalated = True
                    reasons.append(f"HIGH_UNCERTAINTY:{a}")

        state: EligibilityState = (
            "REJECTED" if rejected else ("ESCALATED" if escalated else "ADMITTED")
        )
        if state == "ADMITTED" and not reasons:
            reasons = ["ALL_MANDATORY_CHECKS_PASSED"]

        return EligibilityDecisionRecord(
            instance_id=instance_id,
            evidence_id=evidence_id,
            content_version=content_version,
            state=state,
            reason_codes=list(dict.fromkeys(reasons)),
            mandatory_assessments_present=True,
        )
