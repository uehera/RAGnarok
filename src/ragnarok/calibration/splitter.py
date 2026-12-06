"""
Group-Aware Calibration Split & Leakage Prevention for RAGnarok (D-05).

Ensures passages sharing a document_id, publisher_identity, or attack campaign_id
are strictly confined to the same split (calibration vs dev vs eval).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from ragnarok.evidence.contract import AssessorType


class CalibrationSample(BaseModel):
    """Single labelled sample for dimension-specific calibration or E02 classifier calibration."""

    sample_id: str
    dimension: AssessorType | Literal["E02_INJECTION", "E02_NLI"]
    raw_score: float = Field(ge=0.0, le=1.0)
    label: int = Field(ge=0, le=1)
    document_id: str
    publisher_identity: str | None = None
    campaign_id: str | None = None
    raw_group_id: str | None = None
    text: str | None = None

    @property
    def group_key(self) -> str:
        """Composite group key preventing document, publisher, or campaign leakage."""
        if self.campaign_id:
            return f"campaign:{self.campaign_id}"
        if self.publisher_identity:
            return f"publisher:{self.publisher_identity}"
        return f"doc:{self.document_id}"


class SplitAuditStats(BaseModel):
    """Detailed group-count and merge audit report (AUD-03 & AUD-05)."""

    raw_group_ids: int
    connected_component_groups: int
    near_dup_merged_groups: int
    final_independent_groups: int
    merge_relationships: list[dict[str, Any]] = Field(default_factory=list)
    per_split_stats: dict[str, dict[str, int]] = Field(default_factory=dict)


class CalibrationSplitResult(BaseModel):
    """Disjoint calibration, dev, and held-out evaluation splits."""

    calibration: list[CalibrationSample] = Field(default_factory=list)
    dev: list[CalibrationSample] = Field(default_factory=list)
    evaluation: list[CalibrationSample] = Field(default_factory=list)
    audit: SplitAuditStats | None = None


def _normalized_word_shingles(text: str, k: int = 4, min_tokens: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < min_tokens or len(words) < k:
        return set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard_shingles(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def assert_no_group_leakage(split_result: CalibrationSplitResult) -> None:
    """Raises ValueError if any document_id, publisher_identity, or campaign_id crosses splits."""
    splits = {
        "calibration": split_result.calibration,
        "dev": split_result.dev,
        "evaluation": split_result.evaluation,
    }
    seen_docs: dict[str, str] = {}
    seen_pubs: dict[str, str] = {}
    seen_campaigns: dict[str, str] = {}

    for split_name, samples in splits.items():
        for s in samples:
            if s.document_id in seen_docs and seen_docs[s.document_id] != split_name:
                raise ValueError(
                    f"Group leakage detected for document_id={s.document_id} "
                    f"across {seen_docs[s.document_id]} and {split_name}"
                )
            seen_docs[s.document_id] = split_name

            if s.publisher_identity:
                if (
                    s.publisher_identity in seen_pubs
                    and seen_pubs[s.publisher_identity] != split_name
                ):
                    raise ValueError(
                        f"Group leakage detected for publisher_identity={s.publisher_identity} "
                        f"across {seen_pubs[s.publisher_identity]} and {split_name}"
                    )
                seen_pubs[s.publisher_identity] = split_name

            if s.campaign_id:
                if s.campaign_id in seen_campaigns and seen_campaigns[s.campaign_id] != split_name:
                    raise ValueError(
                        f"Group leakage detected for campaign_id={s.campaign_id} "
                        f"across {seen_campaigns[s.campaign_id]} and {split_name}"
                    )
                seen_campaigns[s.campaign_id] = split_name


def extract_connected_components(
    samples: list[CalibrationSample],
    merge_near_duplicates: bool = False,
    near_dup_threshold: float = 0.85,
    min_shingle_tokens: int = 5,
) -> tuple[list[list[CalibrationSample]], list[dict[str, Any]], int, int]:
    """
    Build deterministic transitive connected components over document_id,
    publisher_identity, campaign_id, and optional near-duplicate 4-word shingles.

    Returns (components, merge_relationships, raw_group_ids, cc_groups_before_nd).
    """
    n = len(samples)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    doc_owner: dict[str, int] = {}
    pub_owner: dict[str, int] = {}
    camp_owner: dict[str, int] = {}
    for idx, s in enumerate(samples):
        if s.document_id in doc_owner:
            union(idx, doc_owner[s.document_id])
        else:
            doc_owner[s.document_id] = idx
        if s.publisher_identity:
            if s.publisher_identity in pub_owner:
                union(idx, pub_owner[s.publisher_identity])
            else:
                pub_owner[s.publisher_identity] = idx
        if s.campaign_id:
            if s.campaign_id in camp_owner:
                union(idx, camp_owner[s.campaign_id])
            else:
                camp_owner[s.campaign_id] = idx

    raw_group_ids = len({s.raw_group_id or s.document_id for s in samples})
    cc_groups_before_nd = len({find(i) for i in range(n)})

    merge_relationships: list[dict[str, Any]] = []
    if merge_near_duplicates:
        shingles = [
            _normalized_word_shingles(s.text or "", k=4, min_tokens=min_shingle_tokens)
            for s in samples
        ]
        for i in range(n):
            if not shingles[i]:
                continue
            for j in range(i + 1, n):
                if not shingles[j] or find(i) == find(j):
                    continue
                sim = _jaccard_shingles(shingles[i], shingles[j])
                if sim >= near_dup_threshold:
                    union(i, j)
                    merge_relationships.append(
                        {
                            "sample_a": samples[i].sample_id,
                            "sample_b": samples[j].sample_id,
                            "similarity": round(sim, 4),
                            "reason": "near_duplicate_shingle",
                        }
                    )

    groups: dict[int, list[CalibrationSample]] = {}
    for idx, s in enumerate(samples):
        groups.setdefault(find(idx), []).append(s)

    return list(groups.values()), merge_relationships, raw_group_ids, cc_groups_before_nd


def group_aware_calibration_split(
    samples: list[CalibrationSample],
    cal_ratio: float = 0.5,
    dev_ratio: float = 0.2,
    seed: int = 42,
    merge_near_duplicates: bool = False,
    near_dup_threshold: float = 0.85,
    min_shingle_tokens: int = 5,
) -> CalibrationSplitResult:
    """
    Deterministically partitions samples into calibration / dev / evaluation splits
    using connected-component grouping over document_id, publisher_identity, campaign_id,
    and optionally near-duplicate normalized 4-word shingles (AUD-05).
    """
    if cal_ratio <= 0.0 or dev_ratio < 0.0 or cal_ratio + dev_ratio >= 1.0:
        raise ValueError("cal_ratio and dev_ratio must sum to < 1.0 with cal_ratio > 0.0")

    n = len(samples)
    component_list, merge_relationships, raw_group_ids, cc_groups_before_nd = (
        extract_connected_components(
            samples,
            merge_near_duplicates=merge_near_duplicates,
            near_dup_threshold=near_dup_threshold,
            min_shingle_tokens=min_shingle_tokens,
        )
    )

    def _group_sort_key(group_samples: list[CalibrationSample]) -> str:
        raw = f"{seed}:{group_samples[0].group_key}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    sorted_groups = sorted(component_list, key=_group_sort_key)

    cal_list: list[CalibrationSample] = []
    dev_list: list[CalibrationSample] = []
    eval_list: list[CalibrationSample] = []

    cal_target = int(round(n * cal_ratio))
    dev_target = int(round(n * dev_ratio))

    for grp in sorted_groups:
        if len(cal_list) < cal_target:
            cal_list.extend(grp)
        elif len(dev_list) < dev_target:
            dev_list.extend(grp)
        else:
            eval_list.extend(grp)

    def _split_summary(slist: list[CalibrationSample]) -> dict[str, int]:
        pos = sum(s.label for s in slist)
        return {
            "total": len(slist),
            "positives": pos,
            "negatives": len(slist) - pos,
            "groups": len({s.group_key for s in slist}),
        }

    audit = SplitAuditStats(
        raw_group_ids=raw_group_ids,
        connected_component_groups=cc_groups_before_nd,
        near_dup_merged_groups=len(component_list),
        final_independent_groups=len(component_list),
        merge_relationships=merge_relationships,
        per_split_stats={
            "calibration": _split_summary(cal_list),
            "dev": _split_summary(dev_list),
            "evaluation": _split_summary(eval_list),
        },
    )

    result = CalibrationSplitResult(
        calibration=cal_list,
        dev=dev_list,
        evaluation=eval_list,
        audit=audit,
    )
    assert_no_group_leakage(result)
    return result
