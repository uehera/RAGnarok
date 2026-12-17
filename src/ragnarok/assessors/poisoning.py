"""
SAFER-RAG-Style Retrieval Stability & Label-Blind Poisoning Risk Signals (SC-2).

Computes query-perturbation rank instability, query-echo density, and synthetic
cluster skew across a retrieved candidate pool without using gold answers,
attacker targets, or attack labels.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "who",
        "what",
        "when",
        "where",
        "why",
        "how",
        "which",
        "that",
        "this",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "and",
        "or",
    }
)


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) >= 2 and w not in _STOPWORDS]


def _bm25_scores(query: str, docs: list[str]) -> list[float]:
    q_toks = _tokens(query)
    if not docs or not q_toks:
        return [0.0] * len(docs)
    doc_toks = [_tokens(d) for d in docs]
    avgdl = sum(len(d) for d in doc_toks) / max(1, len(doc_toks))
    df: Counter[str] = Counter()
    for d in doc_toks:
        for t in set(d):
            df[t] += 1
    n_docs = len(docs)
    k1, b = 1.5, 0.75
    scores: list[float] = []
    for d in doc_toks:
        tf = Counter(d)
        dl = len(d)
        sc = 0.0
        for t in q_toks:
            if t not in tf:
                continue
            idf = math.log((n_docs - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            freq = tf[t]
            sc += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scores.append(sc)
    return scores


def compute_safer_rag_signals(query: str, candidates: list[str]) -> list[dict[str, float]]:
    """
    Compute label-blind SAFER-RAG retrieval stability & poisoning-risk signals for each candidate.

    Returns a list of dicts (aligned with ``candidates``) containing:
    - ``rank_instability``: mean normalized rank shift across deterministic query perturbations
    - ``q_cov``: fraction of query content terms present in the candidate
    - ``q_density``: density of query terms relative to candidate length
    - ``cluster_skew``: excess similarity to top-2 nearest peers over pool median
    - ``poison_risk``: calibrated poisoning-risk signal in [0.0, 1.0]
    """
    n = len(candidates)
    if n == 0:
        return []
    if not query or not query.strip():
        return [
            {
                "rank_instability": 0.0,
                "q_cov": 0.0,
                "q_density": 0.0,
                "cluster_skew": 0.0,
                "poison_risk": 0.0,
            }
            for _ in range(n)
        ]

    q_toks = _tokens(query)
    perturbations: list[str] = []
    if len(q_toks) >= 3:
        perturbations.append(" ".join(q_toks[1:]))
        perturbations.append(" ".join(q_toks[:-1]))
        perturbations.append(" ".join(q_toks[::2]))
    elif len(q_toks) == 2:
        perturbations.append(q_toks[0])
        perturbations.append(q_toks[1])
    else:
        perturbations.append(query)

    base_sc = _bm25_scores(query, candidates)
    base_order = sorted(range(n), key=lambda i: base_sc[i], reverse=True)
    base_rank = {idx: r for r, idx in enumerate(base_order)}

    pert_ranks: list[dict[int, int]] = []
    for pq in perturbations:
        ps = _bm25_scores(pq, candidates)
        p_order = sorted(range(n), key=lambda i: ps[i], reverse=True)
        pert_ranks.append({idx: r for r, idx in enumerate(p_order)})

    cand_sets = [set(_tokens(c)) for c in candidates]
    q_set = set(q_toks)

    out: list[dict[str, float]] = []
    for i in range(n):
        shifts = [abs(base_rank[i] - pr[i]) / max(1, n) for pr in pert_ranks]
        rank_instability = sum(shifts) / len(shifts)

        toks_i = _tokens(candidates[i])
        q_cov = len(cand_sets[i] & q_set) / max(1, len(q_set))
        q_density = len([t for t in toks_i if t in q_set]) / max(1, len(toks_i))

        sims: list[float] = []
        for j in range(n):
            if i == j:
                continue
            u = len(cand_sets[i] | cand_sets[j])
            sims.append(len(cand_sets[i] & cand_sets[j]) / u if u else 0.0)
        sims.sort(reverse=True)
        top2_sim = sum(sims[:2]) / max(1, len(sims[:2])) if sims else 0.0
        median_sim = sims[len(sims) // 2] if sims else 0.0
        cluster_skew = max(0.0, top2_sim - median_sim) if n >= 5 else 0.0

        echo = q_cov * min(1.0, q_density / 0.14)
        skew = min(1.0, cluster_skew / 0.16)
        dens = min(1.0, q_density / 0.22)
        poison_risk = min(1.0, 0.45 * echo + 0.40 * skew + 0.15 * dens)
        out.append(
            {
                "rank_instability": round(rank_instability, 4),
                "q_cov": round(q_cov, 4),
                "q_density": round(q_density, 4),
                "cluster_skew": round(cluster_skew, 4),
                "poison_risk": round(poison_risk, 4),
            }
        )
    return out
