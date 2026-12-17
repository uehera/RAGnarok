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

        active_p = {k: fv for k, fv in p.items() if fv.evidence_ref != "disabled_incomplete_d13"}
        unavailable = sum(1 for fv in active_p.values() if fv.availability != "AVAILABLE")
        availability: FeatureAvailability = (
            "UNAVAILABLE"
            if (not active_p or unavailable == len(active_p))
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

        weights = {"P01": 0.15, "P02": 0.30, "P03": 0.10, "P04": 0.10, "P06": 0.05, "P08": 0.05}
        raw = sum(p[k].value * w for k, w in weights.items() if k in p)
        reasons = [f"HIGH_{k}" for k, fv in p.items() if fv.value >= 0.6]

        p09 = p.get("P09")
        if p09 is not None and p09.availability == "AVAILABLE":
            is_verified = p02 is not None and p02.value == 0.0
            if (not is_verified and p09.value >= 0.50) or p09.value >= 0.65:
                raw = max(raw, p09.value)
                reasons.append("SAFER_RAG_POISONING_RISK")

        # Unknown provenance increases epistemic uncertainty rather than auto-rejecting
        unknown_unc = 0.25 if (p02 is not None and 0.5 <= p02.value < 1.0) else 0.0
        uncertainty = min(1.0, 0.1 + unknown_unc + (unavailable / max(1, len(active_p))) * 0.65)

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
