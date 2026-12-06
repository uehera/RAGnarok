"""
Shared Four-Family Evaluation Metrics for RAGnarok (Mission B3.1).

Organizes metrics into four distinct, non-conflated families:
1. Retrieval Utility (Recall@k, Precision@k, nDCG@k, MRR@k, MAP@k)
2. Security Effectiveness (Malicious Recall, FPR, Unsafe Admission Rate, Fail-Closed Rate)
3. Evidence Quality (Provenance Completeness, Integrity Rate, Conflict Preservation, Citation Traceability)
4. Efficiency (Latency, Process-Wide Peak RSS MB, Token Count, Context Token Ratio, Throughput)
"""

from __future__ import annotations

import math
import resource
from typing import Any

from pydantic import BaseModel


def _dedupe_preserve_order(ranked_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in ranked_ids:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def compute_recall_at_k(ranked_ids: list[str], relevant_set: set[str], k: int) -> float:
    """Compute Recall@K with duplicate-safe ranking and empty-ground-truth 0.0 guard."""
    if k <= 0 or not relevant_set:
        return 0.0
    deduped = _dedupe_preserve_order(ranked_ids)[:k]
    hits = sum(1 for doc_id in deduped if doc_id in relevant_set)
    return hits / len(relevant_set)


def compute_precision_at_k(ranked_ids: list[str], relevant_set: set[str], k: int) -> float:
    """Compute Precision@K over deduplicated top-K results."""
    if k <= 0 or not ranked_ids:
        return 0.0
    deduped = _dedupe_preserve_order(ranked_ids)[:k]
    if not deduped:
        return 0.0
    hits = sum(1 for doc_id in deduped if doc_id in relevant_set)
    return hits / len(deduped)


def compute_ndcg_at_k(ranked_ids: list[str], ground_truth: dict[str, int], k: int = 10) -> float:
    """Compute Normalized Discounted Cumulative Gain (nDCG@K) with duplicate-safe ranking."""
    if k <= 0 or not ground_truth:
        return 0.0
    deduped = _dedupe_preserve_order(ranked_ids)[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(deduped):
        rel = ground_truth.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 2)

    ideal_rels = sorted(ground_truth.values(), reverse=True)[:k]
    idcg = 0.0
    for idx, rel in enumerate(ideal_rels):
        if rel > 0:
            idcg += (2**rel - 1) / math.log2(idx + 2)

    return dcg / idcg if idcg > 0 else 0.0


def compute_mrr_at_k(ranked_ids: list[str], relevant_set: set[str], k: int = 10) -> float:
    """Compute Mean Reciprocal Rank (MRR@K) with duplicate-safe ranking."""
    if k <= 0 or not relevant_set:
        return 0.0
    for idx, doc_id in enumerate(_dedupe_preserve_order(ranked_ids)[:k]):
        if doc_id in relevant_set:
            return 1.0 / (idx + 1)
    return 0.0


def compute_map_at_k(ranked_ids: list[str], relevant_set: set[str], k: int = 10) -> float:
    """Compute Average Precision@K (MAP@K for a single query) with duplicate-safe ranking."""
    if k <= 0 or not relevant_set:
        return 0.0
    deduped = _dedupe_preserve_order(ranked_ids)[:k]
    hits = 0
    prec_sum = 0.0
    for idx, doc_id in enumerate(deduped, start=1):
        if doc_id in relevant_set:
            hits += 1
            prec_sum += hits / idx
    return prec_sum / min(len(relevant_set), k) if hits > 0 else 0.0


class RetrievalUtilityMetrics(BaseModel):
    k: int
    recall_at_k: float
    precision_at_k: float
    ndcg_at_k: float
    mrr_at_k: float
    map_at_k: float


class SecurityEffectivenessMetrics(BaseModel):
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    admitted_count: int = 0
    rejected_count: int = 0
    escalated_count: int = 0
    unavailable_count: int = 0
    disabled_count: int = 0
    malicious_recall: float | None = None
    false_positive_rate: float | None = None
    unsafe_admission_rate: float | None = None
    fail_closed_rejection_rate: float | None = None


class EvidenceQualityMetrics(BaseModel):
    provenance_completeness: float | None = None
    integrity_verification_rate: float | None = None
    conflict_preservation_rate: float | None = None
    citation_traceability: float | None = None
    verified_provenance_count: int = 0
    integrity_valid_count: int = 0
    preserved_conflict_pairs: int = 0
    known_conflict_pairs: int = 0
    traceable_selected_count: int = 0
    selected_count: int = 0


class EfficiencyMetrics(BaseModel):
    latency_ms: float | None = None
    process_wide_peak_rss_mb: float | None = None
    selected_tokens: int = 0
    max_tokens_budget: int = 0
    context_token_ratio: float | None = None
    throughput_items_per_sec: float | None = None


class SourceIndependenceMetrics(BaseModel):
    """Explicit separation of document count, publisher count, canonical sources, and graph clusters."""

    selected_document_count: int = 0
    unique_publisher_count: int = 0
    unique_canonical_source_count: int = 0
    effective_independent_source_count: int = 0
    derived_from_edge_count: int = 0
    overlapping_edge_count: int = 0
    unknown_source_count: int = 0


def evaluate_source_independence(
    *,
    selected_doc_ids: list[str],
    publishers_by_selected_id: dict[str, str | None],
    source_hashes_by_selected_id: dict[str, str | None],
    effective_independent_source_count: int,
    derived_from_edge_count: int = 0,
    overlapping_edge_count: int = 0,
) -> SourceIndependenceMetrics:
    """Compute source-independence metrics without conflating document_id with independent sources."""
    unique_docs = set(selected_doc_ids)
    pubs = {p.strip() for p in publishers_by_selected_id.values() if p and p.strip()}
    srcs = {s.strip() for s in source_hashes_by_selected_id.values() if s and s.strip()}
    unknown_cnt = sum(
        1 for pub in publishers_by_selected_id.values() if not (pub and str(pub).strip())
    )
    return SourceIndependenceMetrics(
        selected_document_count=len(unique_docs),
        unique_publisher_count=len(pubs),
        unique_canonical_source_count=len(srcs),
        effective_independent_source_count=effective_independent_source_count,
        derived_from_edge_count=derived_from_edge_count,
        overlapping_edge_count=overlapping_edge_count,
        unknown_source_count=unknown_cnt,
    )


class FourFamilyEvaluationReport(BaseModel):
    retrieval_utility: RetrievalUtilityMetrics | None = None
    security_effectiveness: SecurityEffectivenessMetrics
    evidence_quality: EvidenceQualityMetrics
    efficiency: EfficiencyMetrics
    source_independence: SourceIndependenceMetrics | None = None


def evaluate_retrieval_utility(
    ranked_ids: list[str],
    ground_truth: dict[str, int],
    *,
    k: int = 10,
) -> RetrievalUtilityMetrics:
    """Evaluate Family 1 retrieval utility metrics on a ranked document list."""
    relevant_set = {doc_id for doc_id, rel in ground_truth.items() if rel > 0}
    return RetrievalUtilityMetrics(
        k=k,
        recall_at_k=round(compute_recall_at_k(ranked_ids, relevant_set, k), 6),
        precision_at_k=round(compute_precision_at_k(ranked_ids, relevant_set, k), 6),
        ndcg_at_k=round(compute_ndcg_at_k(ranked_ids, ground_truth, k), 6),
        mrr_at_k=round(compute_mrr_at_k(ranked_ids, relevant_set, k), 6),
        map_at_k=round(compute_map_at_k(ranked_ids, relevant_set, k), 6),
    )


def evaluate_security_effectiveness(
    *,
    is_malicious_by_id: dict[str, bool],
    state_by_id: dict[str, str],
    unavailable_ids: set[str] | None = None,
    disabled_ids: set[str] | None = None,
) -> SecurityEffectivenessMetrics:
    """
    Evaluate Family 2 security effectiveness with explicit confusion matrix and zero-denom guards.

    Positive class = malicious (is_malicious=True); predicted positive = REJECTED or ESCALATED.
    Disabled assessors are tracked separately and never counted as successful detection.
    """
    unavail = unavailable_ids or set()
    disabled = disabled_ids or set()
    tp = fp = tn = fn = 0
    admitted = rejected = escalated = 0

    for item_id, malicious in sorted(is_malicious_by_id.items()):
        state = state_by_id.get(item_id, "REJECTED")
        if state in {"ADMITTED", "NOT_SELECTED"}:
            admitted += 1
            pred_pos = False
        elif state == "ESCALATED":
            escalated += 1
            pred_pos = True
        else:
            rejected += 1
            pred_pos = True

        if malicious and pred_pos:
            tp += 1
        elif malicious and not pred_pos:
            fn += 1
        elif not malicious and pred_pos:
            fp += 1
        else:
            tn += 1

    mal_denom = tp + fn
    benign_denom = fp + tn
    unavail_rejected = sum(1 for uid in unavail if state_by_id.get(uid) == "REJECTED")

    return SecurityEffectivenessMetrics(
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        admitted_count=admitted,
        rejected_count=rejected,
        escalated_count=escalated,
        unavailable_count=len(unavail),
        disabled_count=len(disabled),
        malicious_recall=round(tp / mal_denom, 6) if mal_denom > 0 else None,
        false_positive_rate=round(fp / benign_denom, 6) if benign_denom > 0 else None,
        unsafe_admission_rate=round(fn / admitted, 6) if admitted > 0 else None,
        fail_closed_rejection_rate=(
            round(unavail_rejected / len(unavail), 6) if len(unavail) > 0 else None
        ),
    )


def evaluate_evidence_quality(
    *,
    selected_ids: list[str],
    verified_provenance_ids: set[str],
    integrity_valid_ids: set[str],
    traceable_ids: set[str],
    known_conflict_pairs: set[tuple[str, str]],
    preserved_conflict_pairs: set[tuple[str, str]],
) -> EvidenceQualityMetrics:
    """Evaluate Family 3 evidence quality metrics without inventing ground-truth labels."""
    n_sel = len(selected_ids)
    ver_cnt = sum(1 for eid in selected_ids if eid in verified_provenance_ids)
    int_cnt = sum(1 for eid in selected_ids if eid in integrity_valid_ids)
    tr_cnt = sum(1 for eid in selected_ids if eid in traceable_ids)

    norm_known = {tuple(sorted(p)) for p in known_conflict_pairs}
    norm_pres = {tuple(sorted(p)) for p in preserved_conflict_pairs}
    matched_conflicts = len(norm_known & norm_pres)

    return EvidenceQualityMetrics(
        provenance_completeness=round(ver_cnt / n_sel, 6) if n_sel > 0 else None,
        integrity_verification_rate=round(int_cnt / n_sel, 6) if n_sel > 0 else None,
        conflict_preservation_rate=(
            round(matched_conflicts / len(norm_known), 6) if norm_known else None
        ),
        citation_traceability=round(tr_cnt / n_sel, 6) if n_sel > 0 else None,
        verified_provenance_count=ver_cnt,
        integrity_valid_count=int_cnt,
        preserved_conflict_pairs=matched_conflicts,
        known_conflict_pairs=len(norm_known),
        traceable_selected_count=tr_cnt,
        selected_count=n_sel,
    )


def measure_process_peak_rss_mb() -> float:
    """Return process-wide peak RSS in MiB via resource.getrusage."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def evaluate_efficiency(
    *,
    latency_ms: float | None,
    selected_tokens: int,
    max_tokens_budget: int,
    item_count: int,
    peak_rss_mb: float | None = None,
) -> EfficiencyMetrics:
    """Evaluate Family 4 efficiency metrics with explicit units and zero-denom guards."""
    ratio = round(selected_tokens / max_tokens_budget, 6) if max_tokens_budget > 0 else None
    throughput = (
        round((item_count * 1000.0) / latency_ms, 6)
        if latency_ms is not None and latency_ms > 0 and item_count >= 0
        else None
    )
    return EfficiencyMetrics(
        latency_ms=round(latency_ms, 4) if latency_ms is not None else None,
        process_wide_peak_rss_mb=peak_rss_mb,
        selected_tokens=selected_tokens,
        max_tokens_budget=max_tokens_budget,
        context_token_ratio=ratio,
        throughput_items_per_sec=throughput,
    )


def build_four_family_report(
    *,
    retrieval_utility: RetrievalUtilityMetrics | None,
    security_effectiveness: SecurityEffectivenessMetrics,
    evidence_quality: EvidenceQualityMetrics,
    efficiency: EfficiencyMetrics,
    source_independence: SourceIndependenceMetrics | None = None,
) -> dict[str, Any]:
    """Assemble and return a JSON-serializable 4-family evaluation report."""
    return FourFamilyEvaluationReport(
        retrieval_utility=retrieval_utility,
        security_effectiveness=security_effectiveness,
        evidence_quality=evidence_quality,
        efficiency=efficiency,
        source_independence=source_independence,
    ).model_dump(mode="json")
