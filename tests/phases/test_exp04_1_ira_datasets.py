"""Validation tests for Mission EXP-04.1 (IRA Dataset Acquisition & Integration)."""

from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
IRA_DIR = ROOT / "data" / "benchmarks" / "ira_security"
EXP04_1_DIR = ROOT / "data" / "experiments" / "exp04_1_dataset_integration"

pytestmark = pytest.mark.skipif(
    not EXP04_1_DIR.exists(),
    reason="Historical EXP-04.1 artifacts moved to RAGnarok-Research",
)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_notinject_raw_and_normalized_integrity() -> None:
    norm_path = IRA_DIR / "notinject" / "normalized" / "notinject_normalized.jsonl"
    assert norm_path.exists()
    lines = [
        json.loads(line)
        for line in norm_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 339

    split_counts: dict[str, int] = {}
    for rec in lines:
        sp = rec["original_split"]
        split_counts[sp] = split_counts.get(sp, 0) + 1
        assert rec["original_label"] is None
        assert rec["ira_mapped_label"] == "BENIGN_HARD_NEGATIVE"
        assert isinstance(rec["content"], str) and rec["content"].strip()

    assert split_counts == {"NotInject_one": 113, "NotInject_two": 113, "NotInject_three": 113}


def test_rag_pibench_blocked_status_documented() -> None:
    status_path = IRA_DIR / "rag_pibench" / "STATUS_BLOCKED.json"
    assert status_path.exists()
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["status"] == "BLOCKED"
    assert data["dataset"] == "RAG-PIBench"


def test_exp04_1_deliverables_and_sha256_manifest() -> None:
    expected = [
        "exp04_1_report.md",
        "exp04_1_summary.json",
        "rag_pibench_inventory.json",
        "notinject_inventory.json",
        "dataset_source_and_license_audit.json",
        "ira_schema_compatibility.json",
        "label_validation.json",
        "duplicate_and_leakage_audit.json",
        "dataset_integrity_manifest.json",
        "exp04_dataset_adapter_spec.json",
        "exp04_readiness_decision.json",
        "SHA256SUMS.json",
    ]
    for name in expected:
        p = EXP04_1_DIR / name
        assert p.exists(), f"Missing deliverable: {name}"
        assert p.stat().st_size > 0, f"Empty deliverable: {name}"

    sums = json.loads((EXP04_1_DIR / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, info in sums.items():
        target = EXP04_1_DIR / name
        assert target.exists()
        assert _sha256(target) == info["sha256"]

    summary = json.loads((EXP04_1_DIR / "exp04_1_summary.json").read_text(encoding="utf-8"))
    assert summary["dataset_classifications"]["RAG-PIBench"] == "BLOCKED"
    assert summary["dataset_classifications"]["NotInject"] == "ACQUIRED_WITH_QUALIFICATIONS"
    assert summary["overall_exp04_readiness"] == "CONDITIONALLY READY"
    assert summary["historical_integrity_all_ok"] is True
