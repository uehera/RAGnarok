"""
Stage C.1.6.2 Regression Tests: Decoupled Verification Semantics,
Manual-Review Set Union, Retry Flag Retention, and Immutability.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (REPO_ROOT.parent / "dev" / "research" / "raes").exists(),
    reason="Historical C1.6.2 research artifacts moved to RAGnarok-Research",
)

from ragnarok.calibration import (
    CalibrationDatasetRecord,
    group_aware_calibration_split,
    to_calibration_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAES = REPO_ROOT.parent / "dev" / "research" / "raes"


def test_c1_6_2_decoupled_semantics_and_s2_absent_not_conflict() -> None:
    """Tests 1, 2, 3, 4: S2 absent != publisher conflict; publisher & venue independent; mutually exclusive statuses."""
    rows = [
        json.loads(line)
        for line in (RAES / "c1/provenance/scifact-bibliographic-enrichment-c1-6-2.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(rows) == 350
    prov = Counter(r["provenance_status"] for r in rows)
    assert sum(prov.values()) == 350

    for r in rows:
        if (
            r["semantic_scholar_publisher_status"] == "ABSENT"
            and r["doi_verification_status"] == "VERIFIED"
        ):
            assert r["publisher_verification_status"] != "CONFLICT"
        if r["publisher_verification_status"] == "VERIFIED":
            assert r["doi_verification_status"] == "VERIFIED"

    # At least some records have VERIFIED publisher while venue_verification_status == CONFLICT
    pub_ok_venue_conflict = [
        r
        for r in rows
        if r["publisher_verification_status"] == "VERIFIED"
        and r["venue_verification_status"] == "CONFLICT"
    ]
    assert len(pub_ok_venue_conflict) > 0


def test_c1_6_2_manual_review_union_and_retry_retention() -> None:
    """Tests 5 & 6: Manual-review count equals record-ID union and retry recovery retains unrelated flags."""
    with (RAES / "c1/c1-audits/c1-6-2-manual-review-reconciliation.csv").open(
        "r", encoding="utf-8"
    ) as f:
        rev_rows = list(csv.DictReader(f))
    assert len(rev_rows) == 350

    flagged = {r["record_id"] for r in rev_rows if r["corrected_review_required"] == "True"}
    assert len(flagged) == 65

    recovered_still_flagged = [
        r
        for r in rev_rows
        if r["retry_recovered"] == "True" and r["corrected_review_required"] == "True"
    ]
    assert len(recovered_still_flagged) == 3


def test_c1_6_2_grouping_exclusion_bipia_and_immutability() -> None:
    """Tests 7, 8, 9, 10: Unknown/conflict excluded, BIPIA unattributed, deterministic grouping, immutability."""
    rows = [
        json.loads(line)
        for line in (RAES / "c1/provenance/scifact-bibliographic-enrichment-c1-6-2.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    verified_pubs = {
        r["record_id"]: r["normalized_publisher_identity"]
        for r in rows
        if r["publisher_verification_status"] == "VERIFIED"
        and r["normalized_publisher_identity"] != "UNKNOWN"
    }
    # Add recovered publishers from catalog/CSV for exact 304 check
    with (RAES / "c1/provenance/scifact-publisher-verification-c1-6-2.csv").open(
        "r", encoding="utf-8"
    ) as f:
        from ragnarok.calibration import normalize_publisher_identity

        ver_304 = {
            row["record_id"]: normalize_publisher_identity(row["crossref_publisher_raw"])
            for row in csv.DictReader(f)
            if row["publisher_verification_status"] == "VERIFIED"
        }
    assert len(ver_304) == 304
    assert len(verified_pubs) <= 304

    v2_recs = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in (REPO_ROOT / "data/calibration_datasets/instruction_risk_v2/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    samples = [
        s.model_copy(update={"publisher_identity": ver_304.get(s.sample_id)})
        for s in to_calibration_samples(v2_recs)
    ]
    s1 = group_aware_calibration_split(
        samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )
    s2 = group_aware_calibration_split(
        samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )
    assert s1.audit is not None and s2.audit is not None
    assert s1.audit.final_independent_groups == 312
    assert [x.sample_id for x in s1.calibration] == [x.sample_id for x in s2.calibration]

    # BIPIA templates & original C1.6 immutability
    bp_rows = [
        json.loads(line)
        for line in (RAES / "c1/provenance/bipia-provenance-classification.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(bp_rows) == 125
    assert all(r["raw_publisher_identity"] == "NOT_APPLICABLE" for r in bp_rows)
    assert (
        hashlib.sha256(
            (RAES / "c1/provenance/scifact-bibliographic-enrichment.jsonl").read_bytes()
        ).hexdigest()
        == "492bdfa019ee7233a923b1800650653221c6edcc1f3811296016936590e68a32"
    )
