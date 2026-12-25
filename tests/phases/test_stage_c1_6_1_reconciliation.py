"""
Stage C.1.6.1 Regression Tests: Mutually Exclusive Accounting, Conflict Reconciliation,
Publisher Normalization, Unknown Exclusion, and Deterministic Grouping.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[3] / "dev" / "research" / "raes").exists(),
    reason="Historical C1.6.1 research artifacts moved to RAGnarok-Research",
)

from ragnarok.calibration import (
    CalibrationDatasetRecord,
    group_aware_calibration_split,
    normalize_publisher_identity,
    to_calibration_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAES = REPO_ROOT.parent / "dev" / "research" / "raes"


def test_c1_6_1_mutually_exclusive_status_and_conflict_reconciliation() -> None:
    """Verifies 350 SciFact records sum mutually exclusively and reconciles 24 vs 25 conflicts."""
    sf_rows = [
        json.loads(line)
        for line in (RAES / "c1/provenance/scifact-bibliographic-enrichment.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(sf_rows) == 350
    prov = Counter(r["provenance_status"] for r in sf_rows)
    assert sum(prov.values()) == 350
    assert prov == {
        "VERIFIED": 259,
        "PARTIALLY_VERIFIED": 59,
        "AMBIGUOUS_MATCH": 10,
        "UNKNOWN": 22,
    }

    conflicts = [r for r in sf_rows if r["match_status"] == "CONFLICT_REVIEW"]
    assert len(conflicts) == 25
    with_pub = [r for r in conflicts if "publisher_identity" in r["verified_fields"]]
    assert len(with_pub) == 24
    ambig_conflict = [
        r["record_id"] for r in conflicts if r["provenance_status"] == "AMBIGUOUS_MATCH"
    ]
    assert ambig_conflict == ["scifact:885056"]


def test_c1_6_1_publisher_audit_and_unknown_exclusion_in_grouping() -> None:
    """Verifies only VERIFIED publishers enter grouping and deterministic grouping is reproducible."""
    verified_pubs: dict[str, str] = {}
    with (RAES / "c1/provenance/publisher-identity-audit.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["publisher_verification_status"] == "VERIFIED":
                verified_pubs[row["record_id"]] = row["crossref_publisher_normalized"]
    assert len(verified_pubs) == 259
    assert "UNKNOWN" not in verified_pubs.values()
    assert normalize_publisher_identity("UNKNOWN") == "UNKNOWN"

    v2_recs = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in (REPO_ROOT / "data/calibration_datasets/instruction_risk_v2/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    samples = [
        s.model_copy(update={"publisher_identity": verified_pubs.get(s.sample_id)})
        for s in to_calibration_samples(v2_recs)
    ]
    s1 = group_aware_calibration_split(
        samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )
    s2 = group_aware_calibration_split(
        samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )
    assert s1.audit is not None and s2.audit is not None
    assert s1.audit.final_independent_groups == 355
    assert [x.sample_id for x in s1.calibration] == [x.sample_id for x in s2.calibration]


def test_c1_6_1_original_artifacts_unmodified() -> None:
    """Verifies C.1.6 enrichment and v2 records hashes remain unchanged."""
    sf_sha = hashlib.sha256(
        (RAES / "c1/provenance/scifact-bibliographic-enrichment.jsonl").read_bytes()
    ).hexdigest()
    bp_sha = hashlib.sha256(
        (RAES / "c1/provenance/bipia-provenance-classification.jsonl").read_bytes()
    ).hexdigest()
    v2_sha = hashlib.sha256(
        (REPO_ROOT / "data/calibration_datasets/instruction_risk_v2/records.jsonl").read_bytes()
    ).hexdigest()
    assert sf_sha == "492bdfa019ee7233a923b1800650653221c6edcc1f3811296016936590e68a32"
    assert bp_sha == "ff4e6ffbc8fd9f49723776ec05e303d5c4c747d5c207980f13ac0e9df0292145"
    assert v2_sha == "048c8db974a9c9a752c776b9dd958632dd3f809d9ccab98c4fd29ab32d36dc52"
