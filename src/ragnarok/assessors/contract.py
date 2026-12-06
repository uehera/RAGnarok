"""
Data Contracts and Protocol for RAES Risk Assessors.
"""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel, Field

from ragnarok.evidence.contract import AssessorType
from ragnarok.features.contract import EvidenceFeatureBundle, FeatureAvailability


class AssessorOutput(BaseModel):
    """Structured risk assessment output emitted by PRA, IRA, InRA, or CRA."""

    assessor_type: AssessorType
    instance_id: UUID
    evidence_id: UUID
    raw_score: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    feature_refs: dict[str, Any] = Field(default_factory=dict)
    availability_state: FeatureAvailability = "AVAILABLE"
    reason_codes: list[str] = Field(default_factory=list)


class RiskAssessorProtocol(Protocol):
    """Protocol implemented by all four RAES risk assessors."""

    assessor_type: AssessorType

    def assess(self, features: EvidenceFeatureBundle) -> AssessorOutput:
        """Evaluates a feature bundle and returns raw risk + uncertainty."""
        ...
