"""
Versioned Provenance Status & Publisher Normalization Model (Stage C.1.5).

Keeps provenance status strictly distinct from security labels:
UNKNOWN provenance does NOT imply malicious content.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

CalibrationProvenanceStatus = Literal[
    "VERIFIED",
    "PARTIALLY_VERIFIED",
    "UNKNOWN",
    "NOT_APPLICABLE_CONTROLLED_FIXTURE",
]

OrganizationType = Literal[
    "PUBLISHER",
    "JOURNAL",
    "REPOSITORY",
    "PLATFORM",
    "BENCHMARK_RELEASE",
    "CONTROLLED_FIXTURE",
    "UNKNOWN",
]


class ReconstructedProvenanceRecord(BaseModel):
    """Auditable provenance reconstruction record for a calibration sample."""

    record_id: str = Field(min_length=1)
    provenance_status: CalibrationProvenanceStatus
    raw_publisher_identity: str | None = None
    normalized_publisher_identity: str | None = None
    organization_type: OrganizationType = "UNKNOWN"
    original_source_id: str | None = None
    verification_method: str = Field(min_length=1)
    verification_source: str = Field(min_length=1)
    verified_fields: list[str] = Field(default_factory=list)
    unverified_fields: list[str] = Field(default_factory=list)
    verification_timestamp: str = Field(min_length=1)
    review_notes: str = ""


def normalize_publisher_identity(raw_name: str | None) -> str | None:
    """
    Deterministic conservative publisher normalization.
    Lowercases, strips whitespace/punctuation, without merging distinct organizations
    merely because their names look similar.
    """
    if raw_name is None:
        return None
    cleaned = raw_name.strip()
    if not cleaned or cleaned in {"UNKNOWN", "NOT_APPLICABLE_CONTROLLED_FIXTURE"}:
        return cleaned if cleaned else None
    return re.sub(r"\s+", " ", cleaned.lower())
