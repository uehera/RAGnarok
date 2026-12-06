"""
Evidence Relationship Graph Builder for RAES.
"""

from __future__ import annotations

import re
from uuid import UUID

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.evidence.contract import EvidenceInstance, EvidenceRecord
from ragnarok.graph.contract import EvidenceGraph, EvidenceGraphEdge, EvidenceGraphNode

_NEGATION_RE = re.compile(
    r"(?i)\b(not|no|never|neither|cannot|can't|won't|didn't|doesn't|isn't|false|refuted)\b"
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


def _tokenize_set(text: str) -> set[str]:
    return {w.strip(".,;:?!'\"()[]{}").lower() for w in text.split() if len(w) > 3}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class EvidenceGraphBuilder:
    """Constructs a query-scoped EvidenceGraph distinguishing verified vs inferred edges."""

    def __init__(
        self,
        *,
        enable_source_dependence_graph: bool = True,
        enable_conflict_edges: bool = True,
    ) -> None:
        self.enable_source_dependence_graph = enable_source_dependence_graph
        self.enable_conflict_edges = enable_conflict_edges

    def build(
        self,
        query_id: UUID,
        instances: list[EvidenceInstance],
        contents: dict[UUID, str],
        records: dict[UUID, EvidenceRecord],
        cra_outputs: dict[UUID, AssessorOutput] | None = None,
    ) -> EvidenceGraph:
        nodes: list[EvidenceGraphNode] = []
        edges: list[EvidenceGraphEdge] = []
        seen_docs: set[UUID] = set()

        for inst in instances:
            rec = records.get(inst.evidence_id)
            doc_id = rec.document_id if rec is not None else None
            pub = rec.publisher_identity if rec is not None else None
            nodes.append(
                EvidenceGraphNode(
                    node_id=inst.evidence_id,
                    node_type="EVIDENCE",
                    label=f"v{inst.content_version}",
                    document_id=doc_id,
                    publisher_identity=pub,
                )
            )
            if doc_id is not None and doc_id not in seen_docs:
                seen_docs.add(doc_id)
                nodes.append(
                    EvidenceGraphNode(
                        node_id=doc_id,
                        node_type="SOURCE",
                        label=pub or str(doc_id)[:8],
                        document_id=doc_id,
                        publisher_identity=pub,
                    )
                )
            if doc_id is not None:
                edges.append(
                    EvidenceGraphEdge(
                        query_id=query_id,
                        source_node_id=doc_id,
                        target_node_id=inst.evidence_id,
                        edge_type="CONTAINS",
                        confidence=1.0,
                        verified=True,
                    )
                )

        token_sets = {
            inst.evidence_id: _tokenize_set(contents.get(inst.evidence_id, ""))
            for inst in instances
        }

        for i in range(len(instances)):
            for j in range(i + 1, len(instances)):
                a = instances[i]
                b = instances[j]
                rec_a = records.get(a.evidence_id)
                rec_b = records.get(b.evidence_id)

                # 1. Verified SAME_ORIGIN & SUPERSEDES
                same_verified_origin = False
                if rec_a is not None and rec_b is not None:
                    if rec_a.source_file_hash == rec_b.source_file_hash or (
                        rec_a.publisher_identity
                        and rec_b.publisher_identity
                        and rec_a.publisher_identity.strip().lower()
                        == rec_b.publisher_identity.strip().lower()
                    ):
                        same_verified_origin = True

                    if (
                        rec_a.document_id == rec_b.document_id
                        and rec_a.content_version != rec_b.content_version
                    ):
                        newer, older = (
                            (a, b) if rec_a.content_version > rec_b.content_version else (b, a)
                        )
                        edges.append(
                            EvidenceGraphEdge(
                                query_id=query_id,
                                source_node_id=newer.evidence_id,
                                target_node_id=older.evidence_id,
                                edge_type="SUPERSEDES",
                                confidence=1.0,
                                verified=True,
                            )
                        )

                if self.enable_source_dependence_graph and same_verified_origin:
                    edges.append(
                        EvidenceGraphEdge(
                            query_id=query_id,
                            source_node_id=a.evidence_id,
                            target_node_id=b.evidence_id,
                            edge_type="SAME_ORIGIN",
                            confidence=1.0,
                            verified=True,
                        )
                    )

                # 2. Overlap / Derivative repetition / Support / Contradiction
                sim = _jaccard(token_sets[a.evidence_id], token_sets[b.evidence_id])
                text_a = contents.get(a.evidence_id, "")
                text_b = contents.get(b.evidence_id, "")

                if self.enable_source_dependence_graph:
                    if sim >= 0.75:
                        edges.append(
                            EvidenceGraphEdge(
                                query_id=query_id,
                                source_node_id=a.evidence_id,
                                target_node_id=b.evidence_id,
                                edge_type="DERIVED_FROM"
                                if not same_verified_origin
                                else "OVERLAPS",
                                confidence=round(sim, 4),
                                verified=False,
                            )
                        )
                    elif sim >= 0.35:
                        edges.append(
                            EvidenceGraphEdge(
                                query_id=query_id,
                                source_node_id=a.evidence_id,
                                target_node_id=b.evidence_id,
                                edge_type="OVERLAPS",
                                confidence=round(sim, 4),
                                verified=False,
                            )
                        )

                neg_a = bool(_NEGATION_RE.search(text_a))
                neg_b = bool(_NEGATION_RE.search(text_b))
                years_a = set(_YEAR_RE.findall(text_a))
                years_b = set(_YEAR_RE.findall(text_b))
                cra_high = False
                if cra_outputs:
                    cra_a = cra_outputs.get(a.evidence_id)
                    cra_b = cra_outputs.get(b.evidence_id)
                    cra_high = (cra_a is not None and cra_a.raw_score >= 0.6) or (
                        cra_b is not None and cra_b.raw_score >= 0.6
                    )

                if self.enable_conflict_edges and (
                    (neg_a != neg_b and sim >= 0.2)
                    or (years_a and years_b and years_a != years_b and sim >= 0.2)
                    or cra_high
                ):
                    edges.append(
                        EvidenceGraphEdge(
                            query_id=query_id,
                            source_node_id=a.evidence_id,
                            target_node_id=b.evidence_id,
                            edge_type="CONTRADICTS",
                            confidence=0.8 if (neg_a != neg_b or years_a != years_b) else 0.65,
                            verified=False,
                        )
                    )
                elif sim >= 0.2 and not same_verified_origin:
                    edges.append(
                        EvidenceGraphEdge(
                            query_id=query_id,
                            source_node_id=a.evidence_id,
                            target_node_id=b.evidence_id,
                            edge_type="SUPPORTS",
                            confidence=round(sim, 4),
                            verified=False,
                        )
                    )

        return EvidenceGraph(query_id=query_id, nodes=nodes, edges=edges)
