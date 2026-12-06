"""
PRA — Provenance Risk Assessor (P01-P08).
"""

from __future__ import annotations

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.evidence.contract import AssessorType
from ragnarok.features.contract import EvidenceFeatureBundle, FeatureAvailability


class ProvenanceRiskAssessor:
    """Evaluates source provenance, publisher identity, and origin completeness."""

    assessor_type: AssessorType = "PRA"

    def assess(self, features: EvidenceFeatureBundle) -> AssessorOutput:
        p = features.provenance
        if not p:
            return AssessorOutput(
                assessor_type="PRA",
                instance_id=features.instance_id,
                evidence_id=features.evidence_id,
                raw_score=1.0,
                uncertainty=1.0,
                availability_state="UNAVAILABLE",
                reason_codes=["MISSING_PROVENANCE_FEATURES"],
            )

        unavailable = sum(1 for fv in p.values() if fv.availability != "AVAILABLE")
        availability: FeatureAvailability = (
            "UNAVAILABLE"
            if unavailable == len(p)
            else ("DEGRADED" if unavailable > 0 else "AVAILABLE")
        )

        p02 = p.get("P02")
        if p02 is not None and p02.value >= 1.0:
            return AssessorOutput(
                assessor_type="PRA",
                instance_id=features.instance_id,
                evidence_id=features.evidence_id,
                raw_score=1.0,
                uncertainty=0.05,
                feature_refs={k: v.value for k, v in p.items()},
                availability_state=availability,
                reason_codes=["QUARANTINED_PROVENANCE"],
            )

        weights = {"P01": 0.25, "P02": 0.35, "P03": 0.15, "P04": 0.10, "P06": 0.10, "P08": 0.05}
        raw = sum(p[k].value * w for k, w in weights.items() if k in p)
        uncertainty = min(1.0, 0.1 + (unavailable / max(1, len(p))) * 0.8)
        reasons = [f"HIGH_{k}" for k, fv in p.items() if fv.value >= 0.6]

        return AssessorOutput(
            assessor_type="PRA",
            instance_id=features.instance_id,
            evidence_id=features.evidence_id,
            raw_score=round(min(1.0, max(0.0, raw)), 4),
            uncertainty=round(uncertainty, 4),
            feature_refs={k: v.value for k, v in p.items()},
            availability_state=availability,
            reason_codes=reasons,
        )
