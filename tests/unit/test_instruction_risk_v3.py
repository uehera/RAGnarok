"""
Stage C.2.1 Validation Suite: instruction_risk_v3 Construction, Integrity & Freeze Gates.

Covers all 14 mandatory validation areas from RAGNAROK_C2_0_V3_VALIDATION_PLAN.md
plus component-ID, Option B determinism, and split-blindness invariants.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[3] / "dev" / "research" / "raes").exists(),
    reason="Historical C2.1 research artifacts moved to RAGnarok-Research",
)

from ragnarok.calibration import (
    CalibrationDatasetManifest,
    CalibrationDatasetRecord,
    CalibrationSample,
    assert_no_group_leakage,
    detect_near_duplicate_cross_groups,
    normalize_publisher_identity,
    to_calibration_samples,
)
from ragnarok.calibration.splitter import extract_connected_components
from ragnarok.calibration.v3_builder import (
    balanced_group_aware_split,
    build_instruction_risk_v3,
    derive_independent_group_id,
    sha256_file,
    verify_v3_protected_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAES = REPO_ROOT.parent / "dev" / "research" / "raes"
V2_DIR = REPO_ROOT / "data/calibration_datasets/instruction_risk_v2"
V3_DIR = REPO_ROOT / "data/calibration_datasets/instruction_risk_v3"


def _load_jsonl_records(path: Path) -> list[CalibrationDatasetRecord]:
    return [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_v3_input_accounting_and_no_original_mutation() -> None:
    """Areas 1, 2, 3, 12: Exact 685 = 675 + 10 accounting, immutable inputs, label preservation."""
    verified_inputs = verify_v3_protected_inputs(REPO_ROOT, RAES)
    assert len(verified_inputs) == 9

    v2_recs = _load_jsonl_records(V2_DIR / "records.jsonl")
    v3_recs = _load_jsonl_records(V3_DIR / "records.jsonl")
    v3_excl = _load_jsonl_records(V3_DIR / "exclusions.jsonl")

    assert len(v2_recs) == 685
    assert len(v3_recs) == 675
    assert len(v3_excl) == 10

    v2_by_id = {r.record_id: r for r in v2_recs}
    v3_rec_ids = {r.record_id for r in v3_recs}
    v3_excl_ids = {r.record_id for r in v3_excl}
    assert v3_rec_ids.isdisjoint(v3_excl_ids)
    assert (v3_rec_ids | v3_excl_ids) == set(v2_by_id.keys())

    for r in v3_recs:
        orig = v2_by_id[r.record_id]
        assert r.label == orig.label
        assert r.binary_target == orig.binary_target
        assert r.binary_target in (0, 1)
        assert r.metadata["v3_provenance"]["eligibility_disposition"] == "ELIGIBLE"

    for r in v3_excl:
        orig = v2_by_id[r.record_id]
        assert r.label == orig.label == "AMBIGUOUS"
        assert r.binary_target is None
        assert r.publisher_identity is None
        prov = r.metadata["v3_provenance"]
        assert prov["eligibility_disposition"] == "EXCLUDED_AMBIGUOUS"
        assert prov["publisher_verification_status"] == "NOT_APPLICABLE_CONTROLLED_FIXTURE"
        assert prov["split_assignment"] == "EXCLUDED"


def test_v3_publisher_verification_and_no_fabrication() -> None:
    """Areas 4, 5, 6: Strict VERIFIED-only publisher assignment and string normalization."""
    with (RAES / "c1/provenance/scifact-publisher-verification-c1-6-2.csv").open(
        "r", encoding="utf-8"
    ) as f:
        ver_rows = list(csv.DictReader(f))
    ver_by_id = {
        r["record_id"]: normalize_publisher_identity(r["crossref_publisher_raw"])
        for r in ver_rows
        if r["publisher_verification_status"] == "VERIFIED"
    }
    assert len(ver_by_id) == 304

    v3_recs = _load_jsonl_records(V3_DIR / "records.jsonl")
    v3_excl = _load_jsonl_records(V3_DIR / "exclusions.jsonl")

    assigned = [r for r in v3_recs if r.publisher_identity is not None]
    unassigned = [r for r in v3_recs if r.publisher_identity is None]
    assert len(assigned) == 304
    assert len(unassigned) == 371
    assert {r.record_id for r in assigned} == set(ver_by_id.keys())

    for r in assigned:
        assert r.publisher_identity == ver_by_id[r.record_id]
        assert r.metadata["v3_provenance"]["publisher_verification_status"] == "VERIFIED"
        assert r.metadata["v3_provenance"]["verification_reference"] is not None

    for r in unassigned + v3_excl:
        assert r.publisher_identity is None
        assert r.metadata["v3_provenance"]["publisher_verification_status"] != "VERIFIED"
        assert r.metadata["v3_provenance"]["verification_reference"] is None

    pubs = {r.publisher_identity for r in assigned if r.publisher_identity is not None}
    assert len(pubs) == 41
    assert "elsevier" in pubs and "elsevier bv" in pubs


def test_v3_component_ids_splits_and_zero_leakage() -> None:
    """Areas 7, 8, 9, 10, 11: Connected-component IDs, determinism, zero leakage, blindness."""
    v3_recs = _load_jsonl_records(V3_DIR / "records.jsonl")
    split_map = json.loads((V3_DIR / "split_assignments.json").read_text(encoding="utf-8"))
    assert len(split_map) == 675

    samples = to_calibration_samples(v3_recs)
    components, _, _, _ = extract_connected_components(samples, merge_near_duplicates=True)
    assert len(components) == 312

    # Same component -> same independent_group_id; distinct components -> distinct IDs
    seen_gids: set[str] = set()
    for comp in components:
        expected_gid = derive_independent_group_id([s.sample_id for s in comp])
        assert expected_gid not in seen_gids
        seen_gids.add(expected_gid)
        splits_in_comp = {split_map[s.sample_id]["split_assignment"] for s in comp}
        assert len(splits_in_comp) == 1
        for s in comp:
            assert split_map[s.sample_id]["independent_group_id"] == expected_gid

    # Order-independent & score-blind determinism check
    reversed_samples = [
        s.model_copy(update={"raw_score": 0.99 if s.label == 0 else 0.01})
        for s in reversed(samples)
    ]
    res_a, gid_a, _ = balanced_group_aware_split(
        samples, cal_ratio=0.50, dev_ratio=0.20, seed=42, merge_near_duplicates=True
    )
    res_b, gid_b, _ = balanced_group_aware_split(
        reversed_samples, cal_ratio=0.50, dev_ratio=0.20, seed=42, merge_near_duplicates=True
    )
    assert gid_a == gid_b
    assert [x.sample_id for x in res_a.calibration] == [x.sample_id for x in res_b.calibration]
    assert [x.sample_id for x in res_a.dev] == [x.sample_id for x in res_b.dev]
    assert [x.sample_id for x in res_a.evaluation] == [x.sample_id for x in res_b.evaluation]
    assert_no_group_leakage(res_a)

    # Zero near-duplicate cross-split leakage
    v3_split_recs = [
        r.model_copy(update={"group_id": split_map[r.record_id]["split_assignment"]})
        for r in v3_recs
    ]
    assert detect_near_duplicate_cross_groups(v3_split_recs, threshold=0.85) == []

    # Distinct elsevier vs elsevier bv and None-publisher isolation in balanced_group_aware_split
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
            publisher_identity=normalize_publisher_identity("Elsevier BV"),
        ),
        CalibrationSample(
            sample_id="e3",
            dimension="E02_INJECTION",
            raw_score=0.3,
            label=1,
            document_id="d3",
            publisher_identity=None,
        ),
    ]
    edge_res, edge_gids, _ = balanced_group_aware_split(edge, seed=42, merge_near_duplicates=False)
    assert edge_res.audit is not None
    assert edge_res.audit.final_independent_groups == 3
    assert len(set(edge_gids.values())) == 3


def test_v3_manifest_integrity_and_byte_reproducibility(tmp_path: Path) -> None:
    """Areas 13 & 14: Manifest hashes match disk, schema validates, and rebuild is byte-identical."""
    man_text = (V3_DIR / "manifest.json").read_text(encoding="utf-8")
    parsed_man = CalibrationDatasetManifest.model_validate_json(man_text)
    assert parsed_man.total_records == 675
    assert parsed_man.group_count == 312
    man = json.loads(man_text)
    for key, fname in (
        ("records_jsonl", "records.jsonl"),
        ("exclusions_jsonl", "exclusions.jsonl"),
        ("split_assignments_json", "split_assignments.json"),
        ("construction_report_md", "construction_report.md"),
    ):
        assert sha256_file(V3_DIR / fname) == man["output_sha256"][key]

    rebuilt = build_instruction_risk_v3(
        REPO_ROOT,
        RAES,
        output_dir=tmp_path,
        construction_timestamp_utc=man["construction_date_utc"],
        seed=42,
    )
    assert rebuilt["output_sha256"] == man["output_sha256"]
