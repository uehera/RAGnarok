"""Validation tests for Mission EXP-05 (CRA Ablation Evaluation)."""

from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXP05_DIR = ROOT / "data" / "experiments" / "exp05_cra_ablation"

pytestmark = pytest.mark.skipif(
    not EXP05_DIR.exists(),
    reason="Historical EXP-05 artifacts moved to RAGnarok-Research",
)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exp05_deliverables_and_sha256_manifest() -> None:
    expected = [
        "exp05_report.md",
        "exp05_summary.json",
        "exp05_protocol.json",
        "exp05_readiness_report.json",
        "exp05_dataset_manifest.json",
        "exp05_candidate_equivalence.json",
        "exp05_retrieval_metrics.json",
        "exp05_conflict_metrics.json",
        "exp05_corroboration_metrics.json",
        "exp05_source_dependence_metrics.json",
        "exp05_evidence_selection_metrics.json",
        "exp05_security_metrics.json",
        "exp05_efficiency_metrics.json",
        "exp05_statistical_analysis.json",
        "exp05_limitations.md",
        "SHA256SUMS.json",
    ]
    for name in expected:
        p = EXP05_DIR / name
        assert p.exists(), f"Missing deliverable: {name}"
        assert p.stat().st_size > 0, f"Empty deliverable: {name}"

    sums = json.loads((EXP05_DIR / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, info in sums.items():
        target = EXP05_DIR / name
        assert target.exists()
        assert _sha256(target) == info["sha256"]

    summary = json.loads((EXP05_DIR / "exp05_summary.json").read_text(encoding="utf-8"))
    assert summary["execution_status"] == "PASS"
    assert summary["historical_integrity_verified"] is True

    equiv = json.loads((EXP05_DIR / "exp05_candidate_equivalence.json").read_text(encoding="utf-8"))
    for ds_info in equiv.values():
        assert ds_info["identical"] is True
        assert ds_info["full_raes_fingerprint"] == ds_info["no_cra_fingerprint"]
