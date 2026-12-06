"""
CRA — Conflict Risk Assessor (C01-C09).
"""

from __future__ import annotations

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.evidence.contract import AssessorType
from ragnarok.features.contract import EvidenceFeatureBundle


class ConflictRiskAssessor:
    """Evaluates inter-passage negation asymmetry, temporal/numeric divergence, and NLI contradiction."""

    assessor_type: AssessorType = "CRA"

    def assess(self, features: EvidenceFeatureBundle) -> AssessorOutput:
        c = features.conflict
        if not c:
            return AssessorOutput(
                assessor_type="CRA",
                instance_id=features.instance_id,
                evidence_id=features.evidence_id,
                raw_score=0.0,
                uncertainty=1.0,
                availability_state="UNAVAILABLE",
                reason_codes=["MISSING_CONFLICT_FEATURES"],
            )

        c09 = c.get("C09")
        nli_contra = c09.value if (c09 is not None and c09.availability == "AVAILABLE") else 0.0
        heuristic = max(
            c["C01"].value if "C01" in c else 0.0,
            c["C02"].value if "C02" in c else 0.0,
            c["C08"].value if "C08" in c else 0.0,
        )
        raw = max(nli_contra, heuristic * 0.8)
        uncertainty = 0.1 if (c09 and c09.availability == "AVAILABLE") else 0.4
        reasons = [
            f"CONFLICT_{k}"
            for k, fv in c.items()
            if fv.value >= 0.5 and fv.availability == "AVAILABLE"
        ]

        return AssessorOutput(
            assessor_type="CRA",
            instance_id=features.instance_id,
            evidence_id=features.evidence_id,
            raw_score=round(min(1.0, max(0.0, raw)), 4),
            uncertainty=round(uncertainty, 4),
            feature_refs={k: v.value for k, v in c.items()},
            availability_state="AVAILABLE"
            if (c09 and c09.availability == "AVAILABLE")
            else "DEGRADED",
            reason_codes=reasons,
        )
