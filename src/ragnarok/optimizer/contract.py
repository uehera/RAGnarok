"""
Data Contracts for the RAES Evidence Optimizer.
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from ragnarok.graph.contract import GroupingPolicy

SelectionMode = Literal["adaptive", "fixed_budget", "top_k_truncation"]
ConflictSelectionPolicy = Literal["legacy_v1", "symmetric_pair_v2"]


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
    grouping_policy: GroupingPolicy = "legacy_v1"
    gamma_redundancy: float = Field(default=0.0, ge=0.0)
    conflict_selection_policy: ConflictSelectionPolicy = "legacy_v1"
    eta_conflict_pair: float = Field(default=0.25, ge=0.0)
    adaptive_diversity_alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    enable_novelty_relief: bool = False
    novelty_rho: float = Field(default=0.5, ge=0.0, le=1.0)
    min_conflict_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    risk_penalty_weight: float = Field(default=0.0, ge=0.0)
    min_gain_threshold: float | None = None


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
