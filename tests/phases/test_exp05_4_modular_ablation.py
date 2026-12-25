"""Verification tests for Mission EXP-05.4 (Modular Mechanism Ablation Evaluation)."""

from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXP05_4_DIR = ROOT / "data" / "experiments" / "exp05_4_modular_ablation"

pytestmark = pytest.mark.skipif(
    not EXP05_4_DIR.exists(),
    reason="Historical EXP-05.4 artifacts moved to RAGnarok-Research",
)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exp05_4_deliverables_and_sha256_manifest() -> None:
    expected = [
        "exp05_4_report.md",
        "exp05_4_summary.json",
        "exp05_4_protocol.json",
        "exp05_4_readiness_report.json",
        "mechanism_isolation_verification.json",
        "m2_contradiction_metrics.json",
        "m3_conflict_preservation_metrics.json",
        "m4_corroboration_metrics.json",
        "m5a_source_graph_metrics.json",
        "m5c_source_discount_metrics.json",
        "m6_integrated_metrics.json",
        "m1_cra_diagnostic.json",
        "evidence_selection_metrics.json",
        "security_integrity_metrics.json",
        "efficiency_metrics.json",
        "exp05_4_limitations.md",
        "SHA256SUMS.json",
    ]
    for name in expected:
        p = EXP05_4_DIR / name
        assert p.exists(), f"Missing deliverable: {name}"
        assert p.stat().st_size > 0, f"Empty deliverable: {name}"

    sums = json.loads((EXP05_4_DIR / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, info in sums.items():
        target = EXP05_4_DIR / name
        assert target.exists()
        assert _sha256(target) == info["sha256"]

    summary = json.loads((EXP05_4_DIR / "exp05_4_summary.json").read_text(encoding="utf-8"))
    assert summary["execution_status"] == "PASS"
    assert summary["m1_status"] == "NOT_ESTABLISHED_UNDER_FROZEN_CONFIGURATION"
    assert summary["historical_integrity_verified"] is True

    iso = json.loads(
        (EXP05_4_DIR / "mechanism_isolation_verification.json").read_text(encoding="utf-8")
    )
    assert all(iso.values())
