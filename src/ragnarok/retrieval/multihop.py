"""
Deterministic Multi-Hop Retrieval Decomposition & Bridge-Entity Expansion.

Improves multi-document recall on compound/comparison/temporal/inference queries
without requiring extra LLM calls or weakening RAES security/provenance screening.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from uuid import UUID

from ragnarok.retrieval.contract import ChildResultCandidate

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:,\s+and\s+|,\s+while\s+|,\s+whereas\s+|\s+while\s+|\s+whereas\s+|"
    r"\s+compared\s+to\s+|\s+in\s+contrast\s+to\s+|\s+as\s+well\s+as\s+|"
    r"\s+and\s+also\s+|\s+versus\s+|\s+vs\.?\s+|\s+before\s+|\s+after\s+|\s*;\s*)\s*",
    flags=re.IGNORECASE,
)

_TEMPORAL_QUERY_RE = re.compile(
    r"\b(?:when|before|after|since|until|latest|current|currently|recent|recently|"
    r"updated|superseded|deprecated|timeline|chronolog\w*|year|month|quarter|"
    r"q[1-4]|19\d{2}|20\d{2})\b",
    flags=re.IGNORECASE,
)

_TEMPORAL_ANCHOR_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|Q[1-4]\s+20\d{2}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(?:19|20)\d{2}|"
    r"(?:19|20)\d{2}|v\d+\.\d+(?:\.\d+)?)\b",
    flags=re.IGNORECASE,
)

_STOP_CAPS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "In",
        "On",
        "At",
        "By",
        "For",
        "With",
        "From",
        "After",
        "Before",
        "However",
        "Meanwhile",
        "According",
        "Source",
        "Passage",
        "Section",
        "Facebook",
        "Twitter",
        "Whatsapp",
        "Reddit",
        "Email",
        "Share",
        "World",
        "Subscribe",
    }
)


def is_temporal_query(query: str) -> bool:
    """Returns True when the query contains temporal ordering or version-state signals."""
    return bool(_TEMPORAL_QUERY_RE.search(query or ""))


def decompose_multihop_clauses(query: str, max_subqueries: int = 3) -> list[str]:
    """Splits a compound query into focused retrieval clauses while always keeping the original query."""
    cleaned = " ".join(query.split())
    if not cleaned:
        return []
    subqueries: list[str] = [cleaned]
    raw_parts = _CLAUSE_SPLIT_RE.split(cleaned)
    for part in raw_parts:
        candidate = part.strip(" ?.,;:")
        if len(candidate.split()) >= 4 and candidate.lower() != cleaned.lower() and candidate not in subqueries:
            subqueries.append(candidate)
        if len(subqueries) >= max_subqueries:
            break
    return subqueries


def extract_temporal_anchors(query: str, passages: list[str], max_terms: int = 4) -> list[str]:
    """Extracts salient date/version/quarter anchors from Hop-1 passages absent from query."""
    q_lower = (query or "").lower()
    counts: Counter[str] = Counter()
    for text in passages:
        for match in _TEMPORAL_ANCHOR_RE.findall(text):
            norm = " ".join(match.split())
            if norm.lower() in q_lower:
                continue
            counts[norm] += 1
    return [term for term, _ in counts.most_common(max_terms)]


def extract_bridge_terms(query: str, passages: list[str], max_terms: int = 4) -> list[str]:
    """Extracts salient multi-word capitalized entity phrases from Hop-1 passages absent from query."""
    q_lower = query.lower()
    counts: Counter[str] = Counter()
    pattern = re.compile(r"\b([A-Z][a-zA-Z0-9'-]+(?:\s+[A-Z][a-zA-Z0-9'-]+){1,2})\b")
    for text in passages:
        for match in pattern.findall(text):
            words = match.split()
            if words[0] in _STOP_CAPS:
                continue
            if match.lower() in q_lower:
                continue
            counts[match] += 1
    return [term for term, _ in counts.most_common(max_terms)]


def fuse_multihop_candidates(
    candidate_lists: list[list[ChildResultCandidate]],
    *,
    k: int = 60,
    max_per_doc: int = 2,
    top_k: int = 15,
) -> list[ChildResultCandidate]:
    """Fuses multi-hop candidate lists via RRF and enforces per-document diversity."""
    if not candidate_lists:
        return []
    merged: dict[UUID, ChildResultCandidate] = {}
    scores: dict[UUID, float] = {}
    for clist in candidate_lists:
        for rank_idx, cand in enumerate(clist, start=1):
            uid = cand.chunk_id
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + rank_idx)
            if uid not in merged:
                merged[uid] = cand

    ordered = sorted(merged.values(), key=lambda c: scores[c.chunk_id], reverse=True)
    selected: list[ChildResultCandidate] = []
    overflow: list[ChildResultCandidate] = []
    doc_counts: dict[UUID | None, int] = {}

    for cand in ordered:
        cnt = doc_counts.get(cand.document_id, 0)
        if cnt < max_per_doc:
            selected.append(cand)
            doc_counts[cand.document_id] = cnt + 1
        else:
            overflow.append(cand)
        if len(selected) >= top_k:
            break

    if len(selected) < top_k:
        for cand in overflow:
            selected.append(cand)
            if len(selected) >= top_k:
                break

    for rank_idx, cand in enumerate(selected, start=1):
        cand.fusion_score = scores[cand.chunk_id]
        cand.fusion_rank = rank_idx
    return selected


def run_multihop_search(
    query: str,
    search_fn: Callable[[str, int], list[ChildResultCandidate]],
    *,
    per_hop_k: int = 10,
    final_top_k: int = 15,
    max_per_doc: int = 2,
    rrf_k: int = 60,
) -> list[ChildResultCandidate]:
    """Executes Hop-1 clause searches + Hop-2 bridge-entity search and fuses results."""
    subqueries = decompose_multihop_clauses(query)
    if not subqueries:
        return []

    hop1_lists = [search_fn(sq, per_hop_k) for sq in subqueries]
    top_passages: list[str] = [
        cand.content
        for clist in hop1_lists
        for cand in clist[:4]
        if cand.content
    ]
    bridge_terms = extract_bridge_terms(query, top_passages, max_terms=4)
    temporal_terms = (
        extract_temporal_anchors(query, top_passages, max_terms=3)
        if is_temporal_query(query)
        else []
    )
    all_lists = list(hop1_lists)
    combined_anchors = list(dict.fromkeys([*bridge_terms, *temporal_terms]))[:5]
    if combined_anchors:
        bridge_query = f"{query} {' '.join(combined_anchors)}"
        all_lists.append(search_fn(bridge_query, per_hop_k))

    return fuse_multihop_candidates(
        all_lists,
        k=rrf_k,
        max_per_doc=max_per_doc,
        top_k=final_top_k,
    )
