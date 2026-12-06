"""
Data Contracts for RAES Feature Extraction.
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

FeatureAvailability = Literal["AVAILABLE", "UNAVAILABLE", "DEGRADED"]
ExtractionMode = Literal["deterministic", "statistical", "neural"]


class FeatureValue(BaseModel):
    """Single extracted feature with availability state and provenance reference."""

    code: str
    value: float
    availability: FeatureAvailability = "AVAILABLE"
    evidence_ref: str | None = None
    extraction_mode: ExtractionMode = "deterministic"


class EvidenceFeatureBundle(BaseModel):
    """Structured feature vectors grouped by RAES risk dimension."""

    instance_id: UUID
    evidence_id: UUID
    provenance: dict[str, FeatureValue] = Field(default_factory=dict)
    instruction: dict[str, FeatureValue] = Field(default_factory=dict)
    integrity: dict[str, FeatureValue] = Field(default_factory=dict)
    conflict: dict[str, FeatureValue] = Field(default_factory=dict)
