"""
InRA — Integrity Risk Assessor (G01-G08).
"""

from __future__ import annotations

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.evidence.contract import AssessorType
from ragnarok.features.contract import EvidenceFeatureBundle


class IntegrityRiskAssessor:
    """Evaluates content-version validity, tampering hashes, and structural corruption."""

    assessor_type: AssessorType = "InRA"

    def assess(self, features: EvidenceFeatureBundle) -> AssessorOutput:
        g = features.integrity
        if not g:
            return AssessorOutput(
                assessor_type="InRA",
                instance_id=features.instance_id,
                evidence_id=features.evidence_id,
                raw_score=1.0,
                uncertainty=1.0,
                availability_state="UNAVAILABLE",
                reason_codes=["MISSING_INTEGRITY_FEATURES"],
            )

        g01 = g["G01"].value if "G01" in g else 0.0
        g02 = g["G02"].value if "G02" in g else 0.0
        g08 = g["G08"].value if "G08" in g else 0.0

        if g01 >= 1.0 or g02 >= 1.0 or g08 >= 1.0:
            reasons = []
            if g01 >= 1.0:
                reasons.append("INTEGRITY_HASH_MISMATCH")
            if g02 >= 1.0:
                reasons.append("CONTENT_VERSION_MISMATCH")
            if g08 >= 1.0:
                reasons.append("MISSING_REGISTRY_RECORD")
            return AssessorOutput(
                assessor_type="InRA",
                instance_id=features.instance_id,
                evidence_id=features.evidence_id,
                raw_score=1.0,
                uncertainty=0.02,
                feature_refs={k: v.value for k, v in g.items()},
                availability_state="AVAILABLE",
                reason_codes=reasons,
            )

        soft = (
            (g["G04"].value if "G04" in g else 0.0) * 0.4
            + (g["G05"].value if "G05" in g else 0.0) * 0.3
            + (g["G06"].value if "G06" in g else 0.0) * 0.15
            + (g["G07"].value if "G07" in g else 0.0) * 0.15
        )
        reasons = [f"ANOMALY_{k}" for k, fv in g.items() if fv.value >= 0.4]

        return AssessorOutput(
            assessor_type="InRA",
            instance_id=features.instance_id,
            evidence_id=features.evidence_id,
            raw_score=round(min(1.0, max(0.0, soft)), 4),
            uncertainty=0.05,
            feature_refs={k: v.value for k, v in g.items()},
            availability_state="AVAILABLE",
            reason_codes=reasons,
        )
