"""
Stage C.1.3 Regression Tests: NLI Diagnostic Isolation, Label Mapping,
and instruction_risk_v2 Integrity.
"""

from __future__ import annotations

import json

from ragnarok.calibration import validate_and_split_dataset
from ragnarok.core.config import resolve_repo_path
from ragnarok.guardrails.deberta_classifiers import DebertaNLIGroundingClassifier


def test_nli_diagnostic_dataset_isolated_and_intact() -> None:
    """Verifies nli_diagnostic_v1 is stored outside data/calibration_datasets/ and matches its manifest."""
    diag_dir = resolve_repo_path("data/diagnostics/nli_diagnostic_v1")
    assert diag_dir.exists()
    assert not (resolve_repo_path("data/calibration_datasets") / "nli_diagnostic_v1").exists()

    manifest = json.loads((diag_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["review_status"] == "SINGLE_CURATOR_DIAGNOSTIC"
    assert manifest["total_cases"] == 15
    assert manifest["correct_cases"] == 12


def test_nli_wrapper_empty_premise_or_hypothesis_returns_contradiction() -> None:
    """Verifies empty premise/hypothesis does not fail open with entailment=1.0."""
    clf = DebertaNLIGroundingClassifier(strict_fail_closed=True)
    res = clf.predict_grounding_score("", "Hypothesis")
    assert res["entailment"] == 0.0
    assert res["contradiction"] == 1.0


def test_instruction_risk_v2_independent_revalidation() -> None:
    """Independently verifies instruction_risk_v2 checksums, counts, and zero group leakage."""
    rep, split = validate_and_split_dataset(resolve_repo_path("data/calibration_datasets/instruction_risk_v2"))
    assert rep.valid is True
    assert rep.total_records == 685
    assert split is not None and split.audit is not None
    assert split.audit.final_independent_groups == 575
