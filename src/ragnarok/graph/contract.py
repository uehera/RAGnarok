"""
Data Contracts for the RAES Evidence Relationship Graph.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

GraphEdgeType = Literal[
    "SUPPORTS",
    "CONTRADICTS",
    "DERIVED_FROM",
    "SAME_ORIGIN",
    "SUPERSEDES",
    "OVERLAPS",
    "CONTAINS",
]


class EvidenceGraphNode(BaseModel):
    """Node representing an Evidence, Source/Document, or Claim entity."""

    node_id: UUID
    node_type: Literal["EVIDENCE", "SOURCE", "CLAIM"]
    label: str = ""
    document_id: UUID | None = None
    publisher_identity: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceGraphEdge(BaseModel):
    """Directed relationship edge explicitly distinguishing verified vs inferred links."""

    edge_id: UUID = Field(default_factory=uuid4)
    query_id: UUID
    source_node_id: UUID
    target_node_id: UUID
    edge_type: GraphEdgeType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    verified: bool = False


class EvidenceGraph(BaseModel):
    """Query-scoped relationship graph for corroboration and conflict analysis."""

    query_id: UUID
    nodes: list[EvidenceGraphNode] = Field(default_factory=list)
    edges: list[EvidenceGraphEdge] = Field(default_factory=list)

    def independent_support_groups(self, evidence_ids: list[UUID]) -> dict[UUID, int]:
        """
        Clusters evidence IDs connected by SAME_ORIGIN, DERIVED_FROM, or OVERLAPS
        into shared corroboration group IDs so derivative repetition is not double-counted.
        """
        parent: dict[UUID, UUID] = {eid: eid for eid in evidence_ids}

        def find(x: UUID) -> UUID:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: UUID, b: UUID) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for edge in self.edges:
            if (
                edge.edge_type in ("SAME_ORIGIN", "DERIVED_FROM", "OVERLAPS")
                and edge.source_node_id in parent
                and edge.target_node_id in parent
            ):
                union(edge.source_node_id, edge.target_node_id)

        root_to_group: dict[UUID, int] = {}
        result: dict[UUID, int] = {}
        for eid in evidence_ids:
            root = find(eid)
            if root not in root_to_group:
                root_to_group[root] = len(root_to_group)
            result[eid] = root_to_group[root]
        return result

    def contradicting_pairs(self) -> list[tuple[UUID, UUID]]:
        """Returns pairs of evidence IDs linked by CONTRADICTS edges."""
        return [
            (e.source_node_id, e.target_node_id) for e in self.edges if e.edge_type == "CONTRADICTS"
        ]
