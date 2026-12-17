"""
Evidence Relationship Graph Builder for RAES.
"""

from __future__ import annotations

import re
from typing import Any
from uuid import UUID

from ragnarok.assessors.contract import AssessorOutput
from ragnarok.evidence.contract import EvidenceInstance, EvidenceRecord
from ragnarok.graph.contract import (
    EvidenceGraph,
    EvidenceGraphEdge,
    EvidenceGraphNode,
    GroupingPolicy,
)

_PLACEHOLDER_HASHES = {
    "placeholder",
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "dummy",
    "unset",
    "default",
}


def _is_valid_source_hash(source_hash: str | None) -> bool:
    """Return True if source_hash is a non-placeholder digest suitable for lineage checks."""
    if not source_hash:
        return False
    norm = source_hash.strip().lower()
    if len(norm) < 16 or norm in _PLACEHOLDER_HASHES:
        return False
    return not norm.startswith(("placeholder", "unknown", "r1_", "dummy"))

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
        grouping_policy: GroupingPolicy = "legacy_v1",
    ) -> None:
        self.enable_source_dependence_graph = enable_source_dependence_graph
        self.enable_conflict_edges = enable_conflict_edges
        self.grouping_policy = grouping_policy

    def build(
        self,
        query_id: UUID,
        instances: list[EvidenceInstance],
        contents: dict[UUID, str],
        records: dict[UUID, EvidenceRecord],
        cra_outputs: dict[UUID, AssessorOutput] | None = None,
        pairwise_conflicts: dict[tuple[UUID, UUID], dict[str, Any]] | None = None,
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
                    if self.grouping_policy == "verified_lineage_v2":
                        both_verified = (
                            rec_a.provenance_status == "VERIFIED"
                            and rec_b.provenance_status == "VERIFIED"
                        )
                        same_hash = (
                            both_verified
                            and _is_valid_source_hash(rec_a.source_file_hash)
                            and _is_valid_source_hash(rec_b.source_file_hash)
                            and rec_a.source_file_hash.strip().lower()
                            == rec_b.source_file_hash.strip().lower()
                        )
                        if rec_a.document_id == rec_b.document_id or same_hash:
                            same_verified_origin = True
                    else:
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
                    if sim >= 0.85 and not same_verified_origin:
                        edges.append(
                            EvidenceGraphEdge(
                                query_id=query_id,
                                source_node_id=a.evidence_id,
                                target_node_id=b.evidence_id,
                                edge_type="DERIVED_FROM",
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

                pair_entry = None
                if pairwise_conflicts is not None:
                    pair_entry = pairwise_conflicts.get((a.evidence_id, b.evidence_id)) or pairwise_conflicts.get(
                        (b.evidence_id, a.evidence_id)
                    )

                is_pair_conflict = False
                pair_conf_score = 0.0
                if pair_entry is not None:
                    pair_conf_score = float(pair_entry.get("score", 0.0))
                    is_pair_conflict = (
                        pair_entry.get("relation_type") == "CONTRADICTS"
                        or pair_conf_score >= 0.85
                    )
                else:
                    if (neg_a != neg_b and sim >= 0.2) or (years_a and years_b and years_a != years_b and sim >= 0.2):
                        is_pair_conflict = True
                        pair_conf_score = 0.8

                if self.enable_conflict_edges and is_pair_conflict:
                    edges.append(
                        EvidenceGraphEdge(
                            query_id=query_id,
                            source_node_id=a.evidence_id,
                            target_node_id=b.evidence_id,
                            edge_type="CONTRADICTS",
                            confidence=round(min(1.0, max(0.0, pair_conf_score)), 4),
                            verified=False,
                        )
                    )
                elif (
                    pair_entry is not None and float(pair_entry.get("support_score", 0.0)) >= 0.65
                ):
                    supp_conf = max(
                        sim,
                        float(pair_entry.get("support_score", 0.0)) if pair_entry is not None else 0.0,
                    )
                    edges.append(
                        EvidenceGraphEdge(
                            query_id=query_id,
                            source_node_id=a.evidence_id,
                            target_node_id=b.evidence_id,
                            edge_type="SUPPORTS",
                            confidence=round(min(1.0, supp_conf), 4),
                            verified=bool(
                                pair_entry is not None
                                and float(pair_entry.get("support_score", 0.0)) >= 0.65
                                and pair_entry.get("availability_state") == "AVAILABLE"
                            ),
                        )
                    )

        return EvidenceGraph(query_id=query_id, nodes=nodes, edges=edges)
