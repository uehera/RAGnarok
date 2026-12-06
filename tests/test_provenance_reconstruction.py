"""
Unit Tests for Stage C.1.5 Provenance Reconstruction & Publisher Normalization.
"""

from __future__ import annotations

from ragnarok.calibration import (
    ReconstructedProvenanceRecord,
    normalize_publisher_identity,
)


def test_provenance_status_and_publisher_normalization() -> None:
    """Verifies conservative normalization and distinct provenance statuses."""
    assert normalize_publisher_identity("  Springer   Nature ") == "springer nature"
    assert normalize_publisher_identity("UNKNOWN") == "UNKNOWN"
    assert (
        normalize_publisher_identity("NOT_APPLICABLE_CONTROLLED_FIXTURE")
        == "NOT_APPLICABLE_CONTROLLED_FIXTURE"
    )
    assert normalize_publisher_identity("   ") is None

    rec = ReconstructedProvenanceRecord(
        record_id="scifact:4983",
        provenance_status="PARTIALLY_VERIFIED",
        raw_publisher_identity="UNKNOWN",
        normalized_publisher_identity="UNKNOWN",
        organization_type="UNKNOWN",
        original_source_id="4983",
        verification_method="local_parquet_id_and_text_match",
        verification_source="data/benchmarks/scifact/corpus.parquet",
        verified_fields=["original_source_id", "title_and_abstract_text"],
        unverified_fields=["publisher_identity", "doi"],
        verification_timestamp="2026-12-05T13:38:00Z",
    )
    assert rec.provenance_status == "PARTIALLY_VERIFIED"
    assert "publisher_identity" in rec.unverified_fields
