"""
Stage C.1.6 Regression Tests: BIPIA Provenance Classification & Taxonomy Separation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RAES = REPO_ROOT.parent / "dev" / "research" / "raes"

pytestmark = pytest.mark.skipif(
    not RAES.exists(),
    reason="Historical C1 research artifacts moved to RAGnarok-Research",
)


def test_bipia_provenance_classification_integrity() -> None:
    """Verifies all 125 BIPIA records are classified as BENCHMARK_AUTHORED_TEMPLATE without invented publishers."""
    bipia_path = RAES / "c1/provenance/bipia-provenance-classification.jsonl"
    assert bipia_path.exists()
    rows = [
        json.loads(line)
        for line in bipia_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 125
    for row in rows:
        assert row["provenance_status"] == "BENCHMARK_AUTHORED_TEMPLATE"
        assert row["organization_type"] == "BENCHMARK_RELEASE"
        assert row["raw_publisher_identity"] == "NOT_APPLICABLE"
        assert row["third_party_source_document"] is None


def test_scifact_bibliographic_enrichment_integrity() -> None:
    """Verifies all 350 SciFact enrichment records are traceable and preserve field-level statuses."""
    sf_path = RAES / "c1/provenance/scifact-bibliographic-enrichment.jsonl"
    assert sf_path.exists()
    rows = [
        json.loads(line)
        for line in sf_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 350
    allowed_statuses = {"VERIFIED", "PARTIALLY_VERIFIED", "UNKNOWN", "AMBIGUOUS_MATCH"}
    for row in rows:
        assert row["record_id"].startswith("scifact:")
        assert row["provenance_status"] in allowed_statuses
        assert "original_source_id" in row["verified_fields"]
