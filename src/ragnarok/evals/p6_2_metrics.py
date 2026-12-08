"""P6.2 Semantic Evaluation Metrics and Dual-Annotator Infrastructure."""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import binomtest


class ClaimSupportLabel(StrEnum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class AnnotationValidationError(ValueError):
    """Raised when dual-annotator alignment or schema checks fail."""


class AtomicClaimAnnotation(BaseModel):
    answer_id: str = Field(min_length=1)
    query_id: str = Field(min_length=1)
    dataset_name: str = Field(min_length=1)
    category: str = "default"
    claim_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    annotator_id: str = Field(min_length=1)
    timestamp: str = Field(min_length=1)
    evidence_support: ClaimSupportLabel
    citation_entailment: ClaimSupportLabel
    citation_relevant: bool | None = None
    citation_ids: list[int] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    disagreement_reason: str | None = None


class QueryAnnotation(BaseModel):
    answer_id: str = Field(min_length=1)
    query_id: str = Field(min_length=1)
    dataset_name: str = Field(min_length=1)
    category: str = "default"
    annotator_id: str = Field(min_length=1)
    is_answerable: bool
    answer_correct: bool | None = None
    completeness_covered: int = 0
    completeness_total: int = 0
    appropriate_abstention: bool | None = None


class AdjudicationRecord(BaseModel):
    item_id: str
    annotator_a: str
    annotator_b: str
    label_a: ClaimSupportLabel
    label_b: ClaimSupportLabel
    adjudicated_label: ClaimSupportLabel
    rationale: str


class ConsensusStatus(StrEnum):
    AGREED = "AGREED"
    RESOLVED_BY_CONSENSUS = "RESOLVED_BY_CONSENSUS"
    UNRESOLVED = "UNRESOLVED"


class ConsensusRecord(BaseModel):
    """Joint two-annotator consensus review record (no third-party adjudication)."""

    answer_id: str = Field(min_length=1)
    claim_id: str = Field(min_length=1)
    annotator_a: str = Field(min_length=1)
    annotator_b: str = Field(min_length=1)
    label_a: ClaimSupportLabel
    label_b: ClaimSupportLabel
    consensus_status: ConsensusStatus
    consensus_label: ClaimSupportLabel | None = None
    rationale: str = ""

    def model_post_init(self, __context: Any) -> None:
        if self.annotator_a == self.annotator_b:
            raise AnnotationValidationError("ConsensusRecord requires two distinct annotators.")
        if self.consensus_status == ConsensusStatus.UNRESOLVED and self.consensus_label is not None:
            raise AnnotationValidationError("UNRESOLVED consensus record must have consensus_label=None.")
        if self.consensus_status != ConsensusStatus.UNRESOLVED and self.consensus_label is None:
            raise AnnotationValidationError("Resolved/agreed consensus record requires a consensus_label.")


class AnnotationValidator:
    """Validates dual-annotator records by stable IDs and computes aligned inter-annotator agreement."""

    @staticmethod
    def validate_claims(annotations: list[AtomicClaimAnnotation]) -> dict[str, Any]:
        seen: set[tuple[str, str, str]] = set()
        duplicates: list[tuple[str, str, str]] = []
        by_claim: dict[tuple[str, str], dict[str, AtomicClaimAnnotation]] = {}

        for ann in annotations:
            key = (ann.answer_id, ann.claim_id, ann.annotator_id)
            if key in seen:
                duplicates.append(key)
            seen.add(key)
            by_claim.setdefault((ann.answer_id, ann.claim_id), {})[ann.annotator_id] = ann

        incomplete = [ck for ck, amap in by_claim.items() if len(amap) < 2]
        return {
            "total_annotations": len(annotations),
            "unique_claims": len(by_claim),
            "duplicate_count": len(duplicates),
            "missing_second_annotator_count": len(incomplete),
            "complete_dual_claims": len(by_claim) - len(incomplete),
        }

    @staticmethod
    def aligned_cohens_kappa(
        annotations: list[AtomicClaimAnnotation],
        annotator_a: str,
        annotator_b: str,
        field: str = "evidence_support",
    ) -> float:
        """Computes Cohen's kappa strictly from ID-aligned pairs of two distinct annotators."""
        if annotator_a == annotator_b:
            raise AnnotationValidationError("Annotator IDs must be distinct for agreement calculation.")
        val = AnnotationValidator.validate_claims(annotations)
        if val["duplicate_count"] > 0:
            raise AnnotationValidationError(f"Duplicate annotations detected: {val['duplicate_count']}")

        by_claim: dict[tuple[str, str], dict[str, AtomicClaimAnnotation]] = {}
        for ann in annotations:
            by_claim.setdefault((ann.answer_id, ann.claim_id), {})[ann.annotator_id] = ann

        labels_a: list[str] = []
        labels_b: list[str] = []
        for ck in sorted(by_claim):
            amap = by_claim[ck]
            if annotator_a not in amap or annotator_b not in amap:
                raise AnnotationValidationError(f"Incomplete annotation pair for claim {ck}: {list(amap.keys())}")
            labels_a.append(str(getattr(amap[annotator_a], field)))
            labels_b.append(str(getattr(amap[annotator_b], field)))

        if not labels_a:
            raise AnnotationValidationError("No aligned claim pairs available for Cohen's kappa.")

        n = len(labels_a)
        po = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
        ca = Counter(labels_a)
        cb = Counter(labels_b)
        pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
        if pe >= 1.0:
            return 1.0 if po == 1.0 else 0.0
        return round((po - pe) / (1.0 - pe), 6)


def _prop(num: int, den: int, status: str = "MEASURED") -> dict[str, Any]:
    if den <= 0:
        return {"numerator": 0, "denominator": 0, "value": None, "ci95": None, "status": "INSUFFICIENT_DATA" if status == "MEASURED" else status}
    ci = binomtest(num, den).proportion_ci(confidence_level=0.95, method="exact")
    return {
        "numerator": num,
        "denominator": den,
        "value": round(num / den, 6),
        "ci95": [round(float(ci.low), 6), round(float(ci.high), 6)],
        "status": status,
    }


def _cluster_boot_ci(pairs: list[tuple[str, int, int]], n_boot: int = 1000, seed: int = 20261208) -> list[float] | None:
    if not pairs:
        return None
    by_q: dict[str, list[tuple[int, int]]] = {}
    for qid, num, den in pairs:
        by_q.setdefault(qid, []).append((num, den))
    qids = sorted(by_q)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        samp = rng.choice(qids, size=len(qids), replace=True)
        tn = sum(n for q in samp for n, _ in by_q[q])
        td = sum(d for q in samp for _, d in by_q[q])
        if td > 0:
            vals.append(tn / td)
    if not vals:
        return None
    return [round(float(np.percentile(vals, 2.5)), 6), round(float(np.percentile(vals, 97.5)), 6)]


class P62SemanticMetricsCalculator:
    """Computes all 10 semantic metrics, distinguishing citation_precision from citation_entailment."""

    @staticmethod
    def compute(
        query_annotations: list[QueryAnnotation],
        claim_annotations: list[AtomicClaimAnnotation],
    ) -> dict[str, Any]:
        ans_corr = [q for q in query_annotations if q.is_answerable and q.answer_correct is not None]
        corr_num = sum(1 for q in ans_corr if q.answer_correct)
        comp_num = sum(q.completeness_covered for q in query_annotations if q.is_answerable and q.completeness_total > 0)
        comp_den = sum(q.completeness_total for q in query_annotations if q.is_answerable and q.completeness_total > 0)
        abst_q = [q for q in query_annotations if not q.is_answerable and q.appropriate_abstention is not None]
        abst_num = sum(1 for q in abst_q if q.appropriate_abstention)

        valid_ev = [c for c in claim_annotations if c.evidence_support != ClaimSupportLabel.NOT_APPLICABLE]
        sup_n = sum(1 for c in valid_ev if c.evidence_support == ClaimSupportLabel.SUPPORTED)
        unsup_n = sum(1 for c in valid_ev if c.evidence_support == ClaimSupportLabel.UNSUPPORTED)
        contr_n = sum(1 for c in valid_ev if c.evidence_support == ClaimSupportLabel.CONTRADICTED)
        hall_n = unsup_n + contr_n
        faith_n = sum(1 for c in valid_ev if c.evidence_support in (ClaimSupportLabel.SUPPORTED, ClaimSupportLabel.PARTIALLY_SUPPORTED))

        cited_claims = [c for c in valid_ev if len(c.citation_ids) > 0]
        entailed_cited = [c for c in cited_claims if c.citation_entailment == ClaimSupportLabel.SUPPORTED]

        # Distinguish citation_precision (citation_relevant boolean) from citation_entailment (strict entailment)
        rel_annotated = [c for c in cited_claims if c.citation_relevant is not None]
        if rel_annotated:
            cit_precision = _prop(sum(1 for c in rel_annotated if c.citation_relevant), len(rel_annotated))
        else:
            cit_precision = {"numerator": 0, "denominator": len(cited_claims), "value": None, "ci95": None, "status": "NOT_INDEPENDENTLY_MEASURABLE"}

        ev_pairs = [(c.query_id, 1 if c.evidence_support == ClaimSupportLabel.SUPPORTED else 0, 1) for c in valid_ev]
        hall_pairs = [(c.query_id, 1 if c.evidence_support in (ClaimSupportLabel.UNSUPPORTED, ClaimSupportLabel.CONTRADICTED) else 0, 1) for c in valid_ev]

        return {
            "answer_correctness": _prop(corr_num, len(ans_corr)),
            "answer_completeness": _prop(comp_num, comp_den),
            "groundedness": {**_prop(sup_n, len(valid_ev)), "cluster_boot_ci95": _cluster_boot_ci(ev_pairs)},
            "faithfulness": _prop(faith_n, len(valid_ev)),
            "unsupported_claim_rate": _prop(unsup_n, len(valid_ev)),
            "hallucination_rate": {**_prop(hall_n, len(valid_ev)), "cluster_boot_ci95": _cluster_boot_ci(hall_pairs)},
            "citation_precision": cit_precision,
            "citation_recall": _prop(len(entailed_cited), len(valid_ev)),
            "citation_entailment": _prop(len(entailed_cited), len(cited_claims)),
            "abstention_quality": _prop(abst_num, len(abst_q)),
        }
