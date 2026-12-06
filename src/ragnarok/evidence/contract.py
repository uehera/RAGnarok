"""
Data Contracts for the RAES DuckDB Evidence Registry.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

ProvenanceStatus = Literal["VERIFIED", "UNVERIFIED", "UNKNOWN", "QUARANTINED"]
AssessorType = Literal["PRA", "IRA", "InRA", "CRA"]
EligibilityState = Literal["ADMITTED", "REJECTED", "ESCALATED", "NOT_SELECTED"]


class EvidenceRecord(BaseModel):
    """Canonical versioned evidence record stored in DuckDB."""

    evidence_id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    parent_chunk_id: UUID | None = None
    chunk_id: UUID | None = None
    content_version: int = Field(default=1, ge=1)
    source_file_hash: str
    normalized_passage_hash: str
    publisher_identity: str | None = None
    origin_uri: str | None = None
    provenance_status: ProvenanceStatus = "UNKNOWN"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceInstance(BaseModel):
    """Query-specific retrieval instance referencing an exact EvidenceRecord version."""

    instance_id: UUID = Field(default_factory=uuid4)
    query_id: UUID
    evidence_id: UUID
    content_version: int = Field(default=1, ge=1)
    normalized_passage_hash: str
    retrieval_rank: int | None = None
    retrieval_scores: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceAssessmentRecord(BaseModel):
    """Append-only risk assessment record emitted by PRA, IRA, InRA, or CRA."""

    assessment_id: UUID = Field(default_factory=uuid4)
    instance_id: UUID
    evidence_id: UUID
    assessor_type: AssessorType
    raw_score: float | None = None
    calibrated_score: float | None = None
    uncertainty: float | None = None
    calibration_version: str | None = None
    feature_refs: dict[str, Any] = Field(default_factory=dict)
    availability_state: str = "AVAILABLE"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EligibilityDecisionRecord(BaseModel):
    """Immutable append-only eligibility decision record."""

    decision_id: UUID = Field(default_factory=uuid4)
    instance_id: UUID
    evidence_id: UUID
    content_version: int = Field(default=1, ge=1)
    state: EligibilityState
    reason_codes: list[str] = Field(default_factory=list)
    mandatory_assessments_present: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
