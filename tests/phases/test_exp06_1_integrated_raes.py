"""Verification tests for Mission EXP-06.1 (Integrated RAES Execution)."""

from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXP06_1_DIR = ROOT / "data" / "experiments" / "exp06_1_integrated_raes"

pytestmark = pytest.mark.skipif(
    not EXP06_1_DIR.exists(),
    reason="Historical EXP-06.1 artifacts moved to RAGnarok-Research",
)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exp06_1_deliverables_and_sha256_manifest() -> None:
    sums = json.loads((EXP06_1_DIR / "SHA256SUMS.json").read_text(encoding="utf-8"))
    assert len(sums) == 14
    for name, info in sums.items():
        target = EXP06_1_DIR / name
        assert target.exists(), f"Missing: {name}"
        assert _sha256(target) == info["sha256"]

    summary = json.loads((EXP06_1_DIR / "exp06_1_summary.json").read_text(encoding="utf-8"))
    assert summary["execution_status"] == "PASS"
    assert summary["track_b_preflight_passed"] is True
    assert summary["track_e_status"] == "NOT_READY_NOT_EXECUTED"
    assert summary["historical_integrity_verified"] is True

    equiv = json.loads(
        (EXP06_1_DIR / "candidate_pool_equivalence.json").read_text(encoding="utf-8")
    )
    assert len(equiv) == 4
    assert all(v["identical_across_A_B_C"] for v in equiv.values())
