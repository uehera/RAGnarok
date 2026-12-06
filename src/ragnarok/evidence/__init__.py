"""
RAES Evidence Registry Subsystem.

Provides globally unique evidence IDs, canonical EvidenceRecord tracking,
query-specific EvidenceInstances, append-only assessments and decisions,
and exact-version validation against DuckDB.
"""

from ragnarok.evidence.contract import (
    AssessorType,
    EligibilityDecisionRecord,
    EligibilityState,
    EvidenceAssessmentRecord,
    EvidenceInstance,
    EvidenceRecord,
    ProvenanceStatus,
)
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash

__all__ = [
    "AssessorType",
    "EligibilityDecisionRecord",
    "EligibilityState",
    "EvidenceAssessmentRecord",
    "EvidenceInstance",
    "EvidenceRecord",
    "EvidenceRegistry",
    "ProvenanceStatus",
    "compute_normalized_passage_hash",
]
