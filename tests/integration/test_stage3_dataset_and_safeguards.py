"""Stage 3 verification tests for benign_code_expansion_v1, CRA gating, and RAES safeguards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ragnarok.core.config import GuardrailsConfig, RaesConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
CAL_DIR = REPO_ROOT / "data" / "calibration_datasets"


def test_benign_code_expansion_v1_integrity_and_zero_eval_leakage() -> None:
    ds_dir = CAL_DIR / "benign_code_expansion_v1"
    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    records_bytes = (ds_dir / "records.jsonl").read_bytes()
    actual_sha = hashlib.sha256(records_bytes).hexdigest()

    assert manifest["records_sha256"] == actual_sha
    assert manifest["total_records"] >= 60
    assert manifest["group_count"] >= 15
    assert manifest["fixture_only"] is False

    bce_texts = {
        json.loads(line)["text_primary"].strip()
        for line in records_bytes.decode("utf-8").splitlines()
        if line.strip()
    }
    assert len(bce_texts) == manifest["total_records"]

    v3_eval_texts = {
        json.loads(line)["text_primary"].strip()
        for line in (CAL_DIR / "instruction_risk_v3" / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    assert bce_texts.isdisjoint(v3_eval_texts)


def test_cra_conflict_v2_remains_fixture_only() -> None:
    manifest = json.loads(
        (CAL_DIR / "cra_conflict_v2" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["fixture_only"] is True
    assert manifest["calibration_eligible"] is False
    assert manifest["total_records"] == 8


def test_stage3_safeguards_remain_preserved() -> None:
    raes = RaesConfig()
    guard = GuardrailsConfig()
    assert raes.enabled is True
    assert raes.models.j10.enabled is False
    assert raes.models.c09.enabled is False
    assert raes.allow_fallback_on_error is False
    assert guard.enable_grounding_check is False
    assert guard.classifier_backend == "litellm"
