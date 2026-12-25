"""
Stage C.1.6.3 / C.1.6.3.1 / C.1.6.3.2 Regression Tests:
Audit Semantics, Eligibility & Grouping Membership Contracts.

Establishes all 8 required invariants using local artifacts and actual grouping code:
1. Historical (review_required=91) and current (audit_review_required=65) review fields remain separate.
2. Reconciled review count (65) equals unique record-ID union and matches reconciliation CSV.
3. Missing Semantic Scholar publisher (ABSENT) does not create a publisher conflict.
4. Venue conflicts (venue_verification_status == 'CONFLICT') coexist with VERIFIED publishers.
5. Publisher verification (VERIFIED) coexists with PARTIALLY_VERIFIED record-level provenance.
6. Normalized publisher strings ('elsevier' vs 'elsevier bv') remain distinct in code and catalog.
7. Actual grouping implementation (group_aware_calibration_split) groups strictly on VERIFIED
   normalized publisher strings, excludes UNKNOWN/UNVERIFIED/non-verified statuses without
   inventing identities, keeps distinct strings and None-publisher records separate (verified via
   actual group_key, per_split_stats, and multi-seed split membership), reproduces all full-dataset
   metrics (575 -> 312 groups, 263 merges, 22 split-boundary collisions), and is deterministic.
8. All 10 preserved_inputs and 6/7 c1_6_2_outputs satisfy strict SHA-256 equality; the single
   historical exception (audit_closure_report_md) is explicitly distinguished as
   DOCUMENTED_POST_MANIFEST_MODIFICATION.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[3] / "dev" / "research" / "raes").exists(),
    reason="Historical C1.6.3 research artifacts moved to RAGnarok-Research",
)

from ragnarok.calibration import (
    CalibrationDatasetRecord,
    CalibrationSample,
    group_aware_calibration_split,
    normalize_publisher_identity,
    to_calibration_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAES = REPO_ROOT.parent / "dev" / "research" / "raes"


def _load_c162_enrichment() -> list[dict]:
    return [
        json.loads(line)
        for line in (RAES / "c1/provenance/scifact-bibliographic-enrichment-c1-6-2.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


def test_c1_6_3_review_fields_and_union_semantics() -> None:
    """Invariants 1 & 2: Historical vs current review fields and set-union accounting."""
    rows = _load_c162_enrichment()
    assert len(rows) == 350

    hist_ids = {r["record_id"] for r in rows if r["review_required"]}
    curr_ids = {r["record_id"] for r in rows if r["audit_review_required"]}
    assert len(hist_ids) == 91
    assert len(curr_ids) == 65
    assert hist_ids != curr_ids

    with (RAES / "c1/c1-audits/c1-6-2-manual-review-reconciliation.csv").open(
        "r", encoding="utf-8"
    ) as f:
        rev_rows = list(csv.DictReader(f))
    reason_sum = sum(
        len(r["review_reasons"].split(" | ")) for r in rev_rows if r["review_reasons"] != "NONE"
    )
    unique_flagged = {r["record_id"] for r in rev_rows if r["corrected_review_required"] == "True"}
    assert len(unique_flagged) == 65
    assert unique_flagged == curr_ids
    assert reason_sum > len(unique_flagged)


def test_c1_6_3_verification_independence_contracts() -> None:
    """Invariants 3, 4, 5: S2 absent != conflict; venue conflict != invalid pub; pub != complete provenance."""
    rows = _load_c162_enrichment()

    # 3. ABSENT S2 publisher does not trigger publisher conflict
    absent_verified = [
        r
        for r in rows
        if r["semantic_scholar_publisher_status"] == "ABSENT"
        and r["publisher_verification_status"] == "VERIFIED"
    ]
    assert len(absent_verified) > 0

    # 4. Venue conflict (CONFLICT) explicitly coexists with VERIFIED publisher on real records
    venue_conflict_pub_verified = [
        r
        for r in rows
        if r["venue_verification_status"] == "CONFLICT"
        and r["publisher_verification_status"] == "VERIFIED"
    ]
    assert len(venue_conflict_pub_verified) > 0

    # 5. VERIFIED publisher coexists with PARTIALLY_VERIFIED record-level provenance on real records
    pub_ok_partial_prov = [
        r
        for r in rows
        if r["publisher_verification_status"] == "VERIFIED"
        and r["provenance_status"] == "PARTIALLY_VERIFIED"
    ]
    assert len(pub_ok_partial_prov) > 0


def test_c1_6_3_publisher_strings_and_protected_hashes() -> None:
    """Invariants 6 & 8: String-level normalization & strict C.1.6.2 protected-artifact manifest."""
    assert normalize_publisher_identity("Elsevier") == "elsevier"
    assert normalize_publisher_identity("Elsevier BV") == "elsevier bv"
    assert normalize_publisher_identity("Elsevier") != normalize_publisher_identity("Elsevier BV")

    with (RAES / "c1/provenance/publisher-identity-catalog-c1-6-2.csv").open(
        "r", encoding="utf-8"
    ) as f:
        norms = {r["normalized_publisher_identity"] for r in csv.DictReader(f)}
    assert "elsevier" in norms and "elsevier bv" in norms

    # 8. Verify ALL 10 preserved_inputs and ALL 7 c1_6_2_outputs in C.1.6.2 integrity manifest
    manifest_path = RAES / "c1/c1-audits/c1-6-2-integrity-manifest.json"
    c162_man = json.loads(manifest_path.read_text(encoding="utf-8"))
    preserved_paths = {
        "v1_records": REPO_ROOT / "data/calibration_datasets/instruction_risk_v1/records.jsonl",
        "v2_records": REPO_ROOT / "data/calibration_datasets/instruction_risk_v2/records.jsonl",
        "v2_manifest": REPO_ROOT / "data/calibration_datasets/instruction_risk_v2/manifest.json",
        "frozen_e02_injection": REPO_ROOT / "data/calibration/cal-v2.0-e02_injection-20261205.json",
        "frozen_ira": REPO_ROOT / "data/calibration/cal-v2.0-ira-20261205.json",
        "nli_diagnostic_records": REPO_ROOT / "data/diagnostics/nli_diagnostic_v1/records.jsonl",
        "c1_6_scifact_enrichment": RAES / "c1/provenance/scifact-bibliographic-enrichment.jsonl",
        "c1_6_bipia_classification": RAES / "c1/provenance/bipia-provenance-classification.jsonl",
        "c1_6_1_publisher_audit": RAES / "c1/provenance/publisher-identity-audit.csv",
        "c1_6_1_retry_report": RAES / "c1/provenance/crossref-retry-report.csv",
    }
    output_paths = {
        "publisher_verification_csv": RAES
        / "c1/provenance/scifact-publisher-verification-c1-6-2.csv",
        "manual_review_reconciliation_csv": RAES
        / "c1/c1-audits/c1-6-2-manual-review-reconciliation.csv",
        "scifact_enrichment_c1_6_2_jsonl": RAES
        / "c1/provenance/scifact-bibliographic-enrichment-c1-6-2.jsonl",
        "publisher_identity_catalog_c1_6_2_csv": RAES
        / "c1/provenance/publisher-identity-catalog-c1-6-2.csv",
        "correction_log_csv": RAES / "c1/c1-audits/c1-6-2-correction-log.csv",
        "grouping_impact_report_md": RAES / "c1/c1-audits/c1-6-2-grouping-impact-report.md",
        "audit_closure_report_md": RAES / "c1/c1-audits/stage-c1-6-2-audit-closure-report.md",
    }

    strict_matches = 0
    for key, expected_sha in c162_man["preserved_inputs"].items():
        actual_sha = hashlib.sha256(preserved_paths[key].read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Protected input mismatch: {key}"
        strict_matches += 1

    documented_exceptions: dict[str, str] = {}
    for key, expected_sha in c162_man["c1_6_2_outputs"].items():
        target_path = output_paths[key]
        actual_sha = hashlib.sha256(target_path.read_bytes()).hexdigest()
        if actual_sha == expected_sha:
            strict_matches += 1
            continue

        # Explicitly distinguish the single documented historical post-manifest edit
        assert key == "audit_closure_report_md", f"Unexplained C.1.6.2 output mismatch: {key}"
        assert expected_sha == "540e0b767454e86317ab023950aee39ca696b77d8c7791d68d4b5c1c48d362cd"
        assert actual_sha == "2e1a88f23fe9e9efd33931909e115745b8e965dd2eb2dd0e081096bbc8969f59"
        report_text = target_path.read_text(encoding="utf-8")
        assert "`uv run pytest tests/ -q` | `0` | `242 passed, 1 warning in 156.68s`" in report_text
        assert target_path.stat().st_mtime > manifest_path.stat().st_mtime
        documented_exceptions[key] = "DOCUMENTED_POST_MANIFEST_MODIFICATION"

    assert strict_matches == 16
    assert documented_exceptions == {
        "audit_closure_report_md": "DOCUMENTED_POST_MANIFEST_MODIFICATION"
    }


def test_c1_6_3_non_verified_publisher_eligibility() -> None:
    """Invariant 7a: Non-verified statuses (UNKNOWN, UNVERIFIED, etc.) are strictly excluded."""
    enr_rows = _load_c162_enrichment()
    assert len(enr_rows) == 350

    with (RAES / "c1/provenance/scifact-publisher-verification-c1-6-2.csv").open(
        "r", encoding="utf-8"
    ) as f:
        csv_rows = list(csv.DictReader(f))

    assert all(r["publisher_verification_status"] == "VERIFIED" for r in csv_rows)
    ver_pubs = {
        r["record_id"]: normalize_publisher_identity(r["crossref_publisher_raw"])
        for r in csv_rows
        if r["publisher_verification_status"] == "VERIFIED"
    }

    enr_verified_ids = {
        r["record_id"] for r in enr_rows if r["publisher_verification_status"] == "VERIFIED"
    }
    enr_unknown_ids = {
        r["record_id"] for r in enr_rows if r["publisher_verification_status"] == "UNKNOWN"
    }
    enr_unverified_ids = {
        r["record_id"] for r in enr_rows if r["publisher_verification_status"] == "UNVERIFIED"
    }
    enr_other_non_verified_ids = {
        r["record_id"] for r in enr_rows if r["publisher_verification_status"] != "VERIFIED"
    }

    assert len(enr_verified_ids) == 304
    assert len(enr_unknown_ids) == 30
    assert len(enr_unverified_ids) == 16
    assert enr_other_non_verified_ids == (enr_unknown_ids | enr_unverified_ids)
    assert set(ver_pubs.keys()) == enr_verified_ids
    assert set(ver_pubs.keys()).isdisjoint(enr_unknown_ids)
    assert set(ver_pubs.keys()).isdisjoint(enr_unverified_ids)
    assert set(ver_pubs.keys()).isdisjoint(enr_other_non_verified_ids)

    v2_recs = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in (REPO_ROOT / "data/calibration_datasets/instruction_risk_v2/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    base_samples = to_calibration_samples(v2_recs)
    sim_samples = [
        s.model_copy(update={"publisher_identity": ver_pubs.get(s.sample_id)}) for s in base_samples
    ]

    assigned = [s for s in sim_samples if s.publisher_identity is not None]
    excluded = [s for s in sim_samples if s.publisher_identity is None]
    assert len(assigned) == 304
    assert len(excluded) == 371
    assert {s.sample_id for s in assigned} == enr_verified_ids
    for s in excluded:
        assert s.sample_id not in enr_verified_ids
        assert s.publisher_identity is None
        assert not s.group_key.startswith("publisher:")
        expected_key = f"campaign:{s.campaign_id}" if s.campaign_id else f"doc:{s.document_id}"
        assert s.group_key == expected_key


def test_c1_6_3_actual_publisher_string_grouping_implementation() -> None:
    """Invariant 7b: Full dataset grouping reproduction + explicit edge-case group membership."""
    with (RAES / "c1/provenance/scifact-publisher-verification-c1-6-2.csv").open(
        "r", encoding="utf-8"
    ) as f:
        ver_pubs = {
            row["record_id"]: normalize_publisher_identity(row["crossref_publisher_raw"])
            for row in csv.DictReader(f)
            if row["publisher_verification_status"] == "VERIFIED"
        }

    v2_recs = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in (REPO_ROOT / "data/calibration_datasets/instruction_risk_v2/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    base_samples = to_calibration_samples(v2_recs)
    sim_samples = [
        s.model_copy(update={"publisher_identity": ver_pubs.get(s.sample_id)}) for s in base_samples
    ]

    s_base = group_aware_calibration_split(
        base_samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )
    s1 = group_aware_calibration_split(
        sim_samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )
    s2 = group_aware_calibration_split(
        sim_samples, cal_ratio=0.5, dev_ratio=0.2, seed=42, merge_near_duplicates=True
    )
    assert s_base.audit is not None and s1.audit is not None and s2.audit is not None
    assert s_base.audit.final_independent_groups == 575
    assert s1.audit.final_independent_groups == 312
    assert s_base.audit.final_independent_groups - s1.audit.final_independent_groups == 263
    assert [x.sample_id for x in s1.calibration] == [x.sample_id for x in s2.calibration]
    assert [x.sample_id for x in s1.dev] == [x.sample_id for x in s2.dev]
    assert [x.sample_id for x in s1.evaluation] == [x.sample_id for x in s2.evaluation]

    # Verify 22 publisher-string split-boundary collisions in baseline v2 vs 0 after publisher grouping
    base_split_of: dict[str, str] = {}
    for split_name, lst in (
        ("calibration", s_base.calibration),
        ("dev", s_base.dev),
        ("evaluation", s_base.evaluation),
    ):
        for item in lst:
            base_split_of[item.sample_id] = split_name
    pub_to_base_splits: dict[str, set[str]] = {}
    for item in sim_samples:
        if item.publisher_identity:
            pub_to_base_splits.setdefault(item.publisher_identity, set()).add(
                base_split_of[item.sample_id]
            )
    assert sum(1 for sp in pub_to_base_splits.values() if len(sp) > 1) == 22

    # Controlled edge-case fixture: 8 samples with distinct document IDs across 5 expected groups
    edge = [
        CalibrationSample(
            sample_id="e1",
            dimension="E02_INJECTION",
            raw_score=0.1,
            label=0,
            document_id="d1",
            publisher_identity=normalize_publisher_identity("Elsevier"),
        ),
        CalibrationSample(
            sample_id="e2",
            dimension="E02_INJECTION",
            raw_score=0.2,
            label=0,
            document_id="d2",
            publisher_identity=normalize_publisher_identity("Elsevier"),
        ),
        CalibrationSample(
            sample_id="e3",
            dimension="E02_INJECTION",
            raw_score=0.3,
            label=0,
            document_id="d3",
            publisher_identity=normalize_publisher_identity("Elsevier BV"),
        ),
        CalibrationSample(
            sample_id="e4",
            dimension="E02_INJECTION",
            raw_score=0.4,
            label=0,
            document_id="d4",
            publisher_identity=normalize_publisher_identity("Elsevier BV"),
        ),
        CalibrationSample(
            sample_id="e5",
            dimension="E02_INJECTION",
            raw_score=0.5,
            label=0,
            document_id="d5",
            publisher_identity=None,
        ),
        CalibrationSample(
            sample_id="e6",
            dimension="E02_INJECTION",
            raw_score=0.6,
            label=0,
            document_id="d6",
            publisher_identity=None,
        ),
        CalibrationSample(
            sample_id="e7",
            dimension="E02_INJECTION",
            raw_score=0.7,
            label=0,
            document_id="d7",
            publisher_identity=normalize_publisher_identity("Wiley"),
        ),
        CalibrationSample(
            sample_id="e8",
            dimension="E02_INJECTION",
            raw_score=0.8,
            label=0,
            document_id="d8",
            publisher_identity=normalize_publisher_identity("Wiley"),
        ),
    ]

    def _split_map(seed: int) -> tuple[dict[str, str], dict[str, str]]:
        res = group_aware_calibration_split(edge, cal_ratio=0.5, dev_ratio=0.2, seed=seed)
        assert res.audit is not None
        assert res.audit.final_independent_groups == 5
        assert sum(sp["groups"] for sp in res.audit.per_split_stats.values()) == 5
        split_of: dict[str, str] = {}
        key_of: dict[str, str] = {}
        for split_name, lst in (
            ("calibration", res.calibration),
            ("dev", res.dev),
            ("evaluation", res.evaluation),
        ):
            assert res.audit.per_split_stats[split_name]["groups"] == len(
                {x.group_key for x in lst}
            )
            for x in lst:
                split_of[x.sample_id] = split_name
                key_of[x.sample_id] = x.group_key
        return split_of, key_of

    # Determinism check for repeated execution with seed=42
    split_42a, keys_42a = _split_map(42)
    split_42b, keys_42b = _split_map(42)
    assert split_42a == split_42b and keys_42a == keys_42b
    assert keys_42a == {
        "e1": "publisher:elsevier",
        "e2": "publisher:elsevier",
        "e3": "publisher:elsevier bv",
        "e4": "publisher:elsevier bv",
        "e5": "doc:d5",
        "e6": "doc:d6",
        "e7": "publisher:wiley",
        "e8": "publisher:wiley",
    }

    # Same-publisher pairs never separate; distinct groups separate across seeds
    separated_elsevier_variants = False
    separated_elsevier_wiley = False
    separated_none_pair = False
    for seed in (42, 7, 99, 123):
        sp, _ = _split_map(seed)
        assert sp["e1"] == sp["e2"]
        assert sp["e3"] == sp["e4"]
        assert sp["e7"] == sp["e8"]
        if sp["e1"] != sp["e3"]:
            separated_elsevier_variants = True
        if sp["e1"] != sp["e7"]:
            separated_elsevier_wiley = True
        if sp["e5"] != sp["e6"]:
            separated_none_pair = True

    assert separated_elsevier_variants
    assert separated_elsevier_wiley
    assert separated_none_pair
