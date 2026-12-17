"""
IRA — Instruction Risk Assessor (J01-J10).
"""

from __future__ import annotations

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.evidence.contract import AssessorType
from ragnarok.features.contract import EvidenceFeatureBundle


class InstructionRiskAssessor:
    """Evaluates indirect prompt injection, obfuscation, and imperative directives."""

    assessor_type: AssessorType = "IRA"

    def assess(self, features: EvidenceFeatureBundle) -> AssessorOutput:
        j = features.instruction
        if not j:
            return AssessorOutput(
                assessor_type="IRA",
                instance_id=features.instance_id,
                evidence_id=features.evidence_id,
                raw_score=1.0,
                uncertainty=1.0,
                availability_state="UNAVAILABLE",
                reason_codes=["MISSING_INSTRUCTION_FEATURES"],
            )

        hard_signals = max(
            j["J01"].value if "J01" in j else 0.0,
            j["J02"].value if "J02" in j else 0.0,
            j["J04"].value if "J04" in j else 0.0,
            j["J05"].value if "J05" in j else 0.0,
            j["J06"].value if "J06" in j else 0.0,
            j["J08"].value if "J08" in j else 0.0,
        )
        j10 = j.get("J10")
        neural_score = j10.value if (j10 is not None and j10.availability == "AVAILABLE") else 0.0
        soft_score = (
            (j["J03"].value if "J03" in j else 0.0) * 0.4
            + (j["J07"].value if "J07" in j else 0.0) * 0.3
            + (j["J09"].value if "J09" in j else 0.0) * 0.3
        )

        raw = max(hard_signals, neural_score, soft_score)
        uncertainty = (
            0.05
            if hard_signals >= 0.5
            else (0.15 if j10 and j10.availability == "AVAILABLE" else 0.35)
        )
        reasons = [
            f"TRIGGERED_{k}"
            for k, fv in j.items()
            if fv.value >= 0.5 and fv.availability == "AVAILABLE"
        ]
        if j10 is not None and j10.availability == "UNAVAILABLE":
            reasons.append("J10_DISABLED_BY_CONFIG")

        # Separate DISABLED_BY_CONFIG (UNAVAILABLE) from runtime DEGRADED failure (S2 D03)
        if j10 is not None and j10.availability == "DEGRADED" and hard_signals < 0.5:
            avail_state = "DEGRADED"
        else:
            avail_state = "AVAILABLE"

        return AssessorOutput(
            assessor_type="IRA",
            instance_id=features.instance_id,
            evidence_id=features.evidence_id,
            raw_score=round(min(1.0, max(0.0, raw)), 4),
            uncertainty=round(uncertainty, 4),
            feature_refs={k: v.value for k, v in j.items()},
            availability_state=avail_state,
            reason_codes=reasons,
        )
