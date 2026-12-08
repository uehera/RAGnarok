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
from ragnarok.core.config import RaesSecurityMode
from ragnarok.core.exceptions import RaesEnforcementError, RaesPolicyFailureError
from ragnarok.evidence.contract import AssessorType, EligibilityDecisionRecord, EligibilityState


class EligibilityPolicyConfig(BaseModel):
    """Thresholds and mandatory assessor policy for Security Eligibility."""

    # Stored on policy config in P2.1 for P2.3 mode-aware DEGRADED/ESCALATED enforcement.
    security_mode: RaesSecurityMode = Field(default=RaesSecurityMode.NORMAL)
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
        if config is not None and not isinstance(config, EligibilityPolicyConfig):
            raise RaesPolicyFailureError(
                "Invalid policy configuration provided to SecurityEligibilityPolicy.",
                context={"config_type": type(config).__name__},
            )
        self.config = config or EligibilityPolicyConfig()

    def evaluate(
        self,
        instance_id: UUID,
        evidence_id: UUID,
        content_version: int,
        calibrated_risks: dict[AssessorType, CalibratedRisk],
    ) -> EligibilityDecisionRecord:
        try:
            return self._evaluate_internal(
                instance_id=instance_id,
                evidence_id=evidence_id,
                content_version=content_version,
                calibrated_risks=calibrated_risks,
            )
        except RaesEnforcementError:
            raise
        except Exception as exc:
            raise RaesPolicyFailureError(
                "Security eligibility policy evaluation failed.",
                context={
                    "evidence_id": str(evidence_id),
                    "security_mode": str(self.config.security_mode),
                    "error_type": type(exc).__name__,
                },
            ) from exc

    def _evaluate_internal(
        self,
        instance_id: UUID,
        evidence_id: UUID,
        content_version: int,
        calibrated_risks: dict[AssessorType, CalibratedRisk],
    ) -> EligibilityDecisionRecord:
        if not isinstance(calibrated_risks, dict):
            raise RaesPolicyFailureError(
                "calibrated_risks must be a mapping of AssessorType to CalibratedRisk.",
                context={"evidence_id": str(evidence_id)},
            )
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

        valid_states = {"AVAILABLE", "DEGRADED", "UNAVAILABLE"}
        for a in active_mandatory:
            if calibrated_risks[a].availability_state not in valid_states:
                raise RaesPolicyFailureError(
                    "Invalid assessor availability_state.",
                    context={"assessor": a, "evidence_id": str(evidence_id)},
                )

        reasons: list[str] = [
            f"EXPERIMENTAL_DISABLED_ASSESSOR:{a}" for a in self.config.disabled_assessors
        ]
        rejected = False
        escalated = False
        strict_mode = self.config.security_mode in (
            RaesSecurityMode.RESTRICTED,
            RaesSecurityMode.FAIL_CLOSED,
        )

        degraded = [
            a for a in active_mandatory if calibrated_risks[a].availability_state == "DEGRADED"
        ]
        if degraded:
            if strict_mode:
                rejected = True
                for a in degraded:
                    reasons.append(f"DEGRADED_MANDATORY_ASSESSOR:{a}")
                reasons.append(f"POLICY_MODE_REJECTED:{self.config.security_mode.value}")
            else:
                for a in degraded:
                    reasons.append(f"DEGRADED_ASSESSOR:{a}")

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
            high_uncertainty = [
                a
                for a in active_mandatory
                if calibrated_risks[a].uncertainty >= self.config.escalate_uncertainty_threshold
            ]
            if high_uncertainty:
                for a in high_uncertainty:
                    reasons.append(f"HIGH_UNCERTAINTY:{a}")
                if strict_mode:
                    rejected = True
                    reasons.append(f"ESCALATED_REJECTED_BY_MODE:{self.config.security_mode.value}")
                else:
                    escalated = True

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
