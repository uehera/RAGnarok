"""
Data Contracts for the RAES Evidence Optimizer.
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

SelectionMode = Literal["adaptive", "fixed_budget", "top_k_truncation"]


class OptimizerConfig(BaseModel):
    """Parameters governing Evidence Utility selection and sufficiency."""

    max_tokens: int = Field(default=4000, ge=100)
    min_claim_coverage: float = Field(default=0.25, ge=0.0, le=1.0)
    independence_bonus: float = Field(default=0.35, ge=0.0)
    redundancy_penalty: float = Field(default=0.25, ge=0.0)
    preserve_conflicts: bool = True
    enable_corroboration_bonus: bool = True
    enable_source_dependence_discounting: bool = True
    selection_mode: SelectionMode = "adaptive"


class OptimizedEvidenceSet(BaseModel):
    """Output of the Evidence Optimizer, strictly separate from Security Eligibility."""

    query_id: UUID
    selected_evidence_ids: list[UUID] = Field(default_factory=list)
    not_selected_evidence_ids: list[UUID] = Field(default_factory=list)
    independent_source_count: int = 0
    claim_coverage_score: float = 0.0
    utility_score: float = 0.0
    conflicts_preserved: list[tuple[UUID, UUID]] = Field(default_factory=list)
    is_sufficient: bool = False
    sufficiency_reason: str = ""
    total_tokens: int = 0
