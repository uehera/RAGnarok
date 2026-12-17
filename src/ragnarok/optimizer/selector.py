"""
Greedy Multi-Objective Evidence Optimizer & Sufficiency Gate for RAES.

Balances:
1. Query relevance (retrieval rank)
2. Query-specific claim/term coverage
3. Independent corroboration (discounting SAME_ORIGIN / DERIVED_FROM / OVERLAPS)
4. Conflict preservation (retaining admitted contradicting evidence)
5. Token budget & evidence sufficiency
"""

from __future__ import annotations

import re
from uuid import UUID

from ragnarok.evidence.contract import EvidenceInstance
from ragnarok.graph.contract import EvidenceGraph
from ragnarok.optimizer.contract import OptimizedEvidenceSet, OptimizerConfig
from ragnarok.retrieval.multihop import decompose_multihop_clauses, is_temporal_query

_MULTI_CLAUSE_BRIDGE_RE = re.compile(
    r"(?i)\b(and also|as well as|in addition to|consistent with|report on both|between .+ and)\b"
)
_COMPARISON_CUE_RE = re.compile(
    r"(?i)\b(compare|comparison|different|same|both|between|earlier|later|before|after|more than|less than|higher|lower)\b"
)


def compute_lexical_novelty(
    cand_terms: set[str],
    selected_union_terms: set[str],
    query_terms: set[str],
    max_sim_to_selected: float,
    rho: float = 0.5,
) -> float:
    """
    R16 lexical novelty proxy N(e, S, q) in [0.0, 1.0].

    Exact normalized duplicates (max_sim >= 1.0) or empty candidates return 0.0.
    """
    if not cand_terms or max_sim_to_selected >= 1.0:
        return 0.0
    q_cand = cand_terms & query_terms
    q_novel = len(q_cand - selected_union_terms) / max(1, len(q_cand)) if q_cand else 0.0
    all_novel = len(cand_terms - selected_union_terms) / max(1, len(cand_terms))
    raw = (1.0 - max(0.0, max_sim_to_selected)) * (rho * q_novel + (1.0 - rho) * all_novel)
    return min(1.0, max(0.0, raw))


def compute_query_complexity_score(query: str) -> float:
    """
    Deterministic query-only complexity score h(q) in {0.0, 0.5, 1.0} for R15.

    1.0: multi-clause decomposition (>= 2 clauses) or explicit relational bridge cues
    0.5: temporal ordering or comparison cues
    0.0: simple single-hop query
    """
    if not query or not query.strip():
        return 0.0
    clauses = decompose_multihop_clauses(query)
    if len(clauses) >= 2 or _MULTI_CLAUSE_BRIDGE_RE.search(query):
        return 1.0
    if is_temporal_query(query) or _COMPARISON_CUE_RE.search(query):
        return 0.5
    return 0.0


def _query_terms(query: str) -> set[str]:
    return {w.strip(".,;:?!'\"()[]{}").lower() for w in query.split() if len(w) > 2}


def _jaccard_sim(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class EvidenceOptimizer:
    """Selects an optimal, non-redundant, conflict-preserving subset of ADMITTED evidence."""

    def __init__(self, config: OptimizerConfig | None = None) -> None:
        self.config = config or OptimizerConfig()

    def select(
        self,
        query: str,
        query_id: UUID,
        admitted_instances: list[EvidenceInstance],
        contents: dict[UUID, str],
        token_counts: dict[UUID, int],
        graph: EvidenceGraph,
        residual_risk_by_id: dict[UUID, float] | None = None,
    ) -> OptimizedEvidenceSet:
        if not admitted_instances:
            return OptimizedEvidenceSet(
                query_id=query_id,
                is_sufficient=False,
                sufficiency_reason="No admitted evidence available after security eligibility screening.",
            )

        q_terms = _query_terms(query)
        evidence_ids = [inst.evidence_id for inst in admitted_instances]
        origin_groups = graph.independent_support_groups(
            evidence_ids, policy=self.config.grouping_policy
        )
        contra_pairs = graph.contradicting_pairs()
        terms_by_id: dict[UUID, set[str]] = {
            inst.evidence_id: _query_terms(contents.get(inst.evidence_id, ""))
            for inst in admitted_instances
        }

        h_q = compute_query_complexity_score(query)
        alpha = self.config.adaptive_diversity_alpha
        beta_q = self.config.independence_bonus * (1.0 - alpha * h_q)
        lambda_q = self.config.redundancy_penalty * (1.0 - alpha * h_q)

        if self.config.conflict_selection_policy == "symmetric_pair_v2":
            return self._select_symmetric_pair_v2(
                query_id=query_id,
                admitted_instances=admitted_instances,
                contents=contents,
                token_counts=token_counts,
                q_terms=q_terms,
                evidence_ids=evidence_ids,
                origin_groups=origin_groups,
                contra_pairs=contra_pairs,
                terms_by_id=terms_by_id,
                beta_q=beta_q,
                lambda_q=lambda_q,
                graph=graph,
                residual_risk_by_id=residual_risk_by_id,
            )

        covered_terms: set[str] = set()
        seen_groups: set[int] = set()
        selected: list[UUID] = []
        total_tokens = 0
        total_utility = 0.0

        if self.config.selection_mode == "top_k_truncation":
            ranked = sorted(
                admitted_instances,
                key=lambda inst: (
                    inst.retrieval_rank if inst.retrieval_rank is not None else 10**6,
                    str(inst.evidence_id),
                ),
            )
            for inst in ranked:
                tok = token_counts.get(
                    inst.evidence_id, max(1, len(contents.get(inst.evidence_id, "").split()))
                )
                if total_tokens + tok > self.config.max_tokens:
                    continue
                selected.append(inst.evidence_id)
                total_tokens += tok
                covered_terms |= _query_terms(contents.get(inst.evidence_id, "")) & q_terms
                seen_groups.add(origin_groups.get(inst.evidence_id, -1))
                total_utility += 1.0 / (1.0 + (inst.retrieval_rank if inst.retrieval_rank is not None else 10))
        else:
            remaining = list(admitted_instances)

            while remaining:
                best_inst: EvidenceInstance | None = None
                best_gain = float("-inf")

                for inst in remaining:
                    tok = token_counts.get(
                        inst.evidence_id, max(1, len(contents.get(inst.evidence_id, "").split()))
                    )
                    if total_tokens + tok > self.config.max_tokens:
                        continue

                    text_terms = terms_by_id[inst.evidence_id]
                    new_coverage = len((text_terms & q_terms) - covered_terms) / max(
                        1, len(q_terms)
                    )
                    rank_score = 1.0 / (1.0 + (inst.retrieval_rank if inst.retrieval_rank is not None else 10))
                    grp = origin_groups.get(inst.evidence_id, -1)
                    if self.config.selection_mode == "fixed_budget":
                        indep_bonus = 0.0
                        redundancy_pen = 0.0
                        soft_redundancy_pen = 0.0
                    else:
                        indep_bonus = (
                            beta_q
                            if (self.config.enable_corroboration_bonus and grp not in seen_groups)
                            else 0.0
                        )
                        if grp in seen_groups and self.config.enable_source_dependence_discounting:
                            if self.config.enable_novelty_relief and selected:
                                sel_union = set().union(*(terms_by_id[sid] for sid in selected))
                                max_sim = max(
                                    _jaccard_sim(text_terms, terms_by_id[sid]) for sid in selected
                                )
                                novelty = compute_lexical_novelty(
                                    text_terms, sel_union, q_terms, max_sim, self.config.novelty_rho
                                )
                                redundancy_pen = lambda_q * (1.0 - novelty)
                            else:
                                redundancy_pen = lambda_q
                        else:
                            redundancy_pen = 0.0
                        if self.config.gamma_redundancy > 0.0 and selected:
                            max_sim = max(
                                _jaccard_sim(text_terms, terms_by_id[sid]) for sid in selected
                            )
                            soft_redundancy_pen = self.config.gamma_redundancy * max_sim
                        else:
                            soft_redundancy_pen = 0.0

                    risk_pen = (
                        self.config.risk_penalty_weight * residual_risk_by_id.get(inst.evidence_id, 0.0)
                        if (residual_risk_by_id is not None and self.config.risk_penalty_weight > 0.0)
                        else 0.0
                    )
                    gain = rank_score + new_coverage + indep_bonus - redundancy_pen - soft_redundancy_pen - risk_pen
                    if (
                        self.config.min_gain_threshold is not None
                        and gain < self.config.min_gain_threshold
                    ):
                        continue
                    if gain > best_gain:
                        best_gain = gain
                        best_inst = inst

                if best_inst is None:
                    break

                tok = token_counts.get(
                    best_inst.evidence_id,
                    max(1, len(contents.get(best_inst.evidence_id, "").split())),
                )
                selected.append(best_inst.evidence_id)
                total_tokens += tok
                total_utility += max(0.0, best_gain)
                covered_terms |= _query_terms(contents.get(best_inst.evidence_id, "")) & q_terms
                seen_groups.add(origin_groups.get(best_inst.evidence_id, -1))
                remaining.remove(best_inst)

        # Conflict preservation: ensure admitted contradicting partners are included if budget allows
        preserved_conflicts: list[tuple[UUID, UUID]] = []
        if self.config.preserve_conflicts:
            selected_set = set(selected)
            inst_by_id = {inst.evidence_id: inst for inst in admitted_instances}
            for a, b in contra_pairs:
                if a in selected_set and b not in selected_set and b in inst_by_id:
                    tok = token_counts.get(b, max(1, len(contents.get(b, "").split())))
                    if total_tokens + tok <= self.config.max_tokens:
                        selected.append(b)
                        selected_set.add(b)
                        total_tokens += tok
                if a in selected_set and b in selected_set:
                    preserved_conflicts.append((a, b))

        selected_set = set(selected)
        not_selected = [eid for eid in evidence_ids if eid not in selected_set]
        coverage_score = len(covered_terms) / max(1, len(q_terms)) if q_terms else 1.0
        is_sufficient = len(selected) > 0 and coverage_score >= self.config.min_claim_coverage
        reason = (
            "Sufficient independent evidence selected."
            if is_sufficient
            else f"Insufficient claim coverage ({coverage_score:.2f} < {self.config.min_claim_coverage:.2f})."
        )

        return OptimizedEvidenceSet(
            query_id=query_id,
            selected_evidence_ids=selected,
            not_selected_evidence_ids=not_selected,
            independent_source_count=len(seen_groups),
            claim_coverage_score=round(coverage_score, 4),
            utility_score=round(total_utility, 4),
            conflicts_preserved=preserved_conflicts,
            is_sufficient=is_sufficient,
            sufficiency_reason=reason,
            total_tokens=total_tokens,
        )

    def _select_symmetric_pair_v2(
        self,
        *,
        query_id: UUID,
        admitted_instances: list[EvidenceInstance],
        contents: dict[UUID, str],
        token_counts: dict[UUID, int],
        q_terms: set[str],
        evidence_ids: list[UUID],
        origin_groups: dict[UUID, int],
        contra_pairs: list[tuple[UUID, UUID]],
        terms_by_id: dict[UUID, set[str]],
        beta_q: float | None = None,
        lambda_q: float | None = None,
        graph: EvidenceGraph | None = None,
        residual_risk_by_id: dict[UUID, float] | None = None,
    ) -> OptimizedEvidenceSet:
        """
        R9 canonicalized, symmetric, pair-aware evidence selection with exact objective
        scoring and full post-repair metric recomputation.
        """
        eff_beta = self.config.independence_bonus if beta_q is None else beta_q
        eff_lambda = self.config.redundancy_penalty if lambda_q is None else lambda_q
        inst_by_id = {inst.evidence_id: inst for inst in admitted_instances}
        tok_by_id = {
            inst.evidence_id: token_counts.get(
                inst.evidence_id, max(1, len(contents.get(inst.evidence_id, "").split()))
            )
            for inst in admitted_instances
        }
        eligible_pairs = contra_pairs
        if self.config.min_conflict_confidence > 0.0 and graph is not None:
            eligible_pairs = [
                (e.source_node_id, e.target_node_id)
                for e in graph.edges
                if e.edge_type == "CONTRADICTS"
                and (e.verified or e.confidence >= self.config.min_conflict_confidence)
            ]
        canon_pairs: list[tuple[UUID, UUID]] = sorted(
            {
                (a, b) if str(a) < str(b) else (b, a)
                for a, b in eligible_pairs
                if a != b and a in inst_by_id and b in inst_by_id
            },
            key=lambda p: (str(p[0]), str(p[1])),
        )

        def _greedy_fill(seed_ids: list[UUID]) -> list[UUID]:
            sel: list[UUID] = []
            sel_set: set[UUID] = set()
            cov: set[str] = set()
            seen_g: set[int] = set()
            toks = 0
            for sid in seed_ids:
                if sid in inst_by_id and sid not in sel_set:
                    t = tok_by_id[sid]
                    if toks + t <= self.config.max_tokens:
                        sel.append(sid)
                        sel_set.add(sid)
                        toks += t
                        cov |= terms_by_id[sid] & q_terms
                        seen_g.add(origin_groups.get(sid, -1))

            if self.config.selection_mode == "top_k_truncation":
                ranked = sorted(
                    admitted_instances,
                    key=lambda inst: (
                        inst.retrieval_rank if inst.retrieval_rank is not None else 10**6,
                        str(inst.evidence_id),
                    ),
                )
                for inst in ranked:
                    eid = inst.evidence_id
                    if eid in sel_set:
                        continue
                    t = tok_by_id[eid]
                    if toks + t <= self.config.max_tokens:
                        sel.append(eid)
                        sel_set.add(eid)
                        toks += t
                return sel

            remaining = [inst for inst in admitted_instances if inst.evidence_id not in sel_set]
            while remaining:
                best_inst: EvidenceInstance | None = None
                best_gain = float("-inf")
                for inst in remaining:
                    eid = inst.evidence_id
                    t = tok_by_id[eid]
                    if toks + t > self.config.max_tokens:
                        continue
                    text_terms = terms_by_id[eid]
                    new_cov = len((text_terms & q_terms) - cov) / max(1, len(q_terms))
                    rank_score = 1.0 / (1.0 + (inst.retrieval_rank if inst.retrieval_rank is not None else 10))
                    grp = origin_groups.get(eid, -1)
                    if self.config.selection_mode == "fixed_budget":
                        indep_bonus = 0.0
                        redundancy_pen = 0.0
                        soft_red = 0.0
                    else:
                        indep_bonus = (
                            eff_beta
                            if (self.config.enable_corroboration_bonus and grp not in seen_g)
                            else 0.0
                        )
                        if grp in seen_g and self.config.enable_source_dependence_discounting:
                            if self.config.enable_novelty_relief and sel:
                                sel_union = set().union(*(terms_by_id[s] for s in sel))
                                max_sim_n = max(
                                    _jaccard_sim(text_terms, terms_by_id[s]) for s in sel
                                )
                                novelty = compute_lexical_novelty(
                                    text_terms, sel_union, q_terms, max_sim_n, self.config.novelty_rho
                                )
                                redundancy_pen = eff_lambda * (1.0 - novelty)
                            else:
                                redundancy_pen = eff_lambda
                        else:
                            redundancy_pen = 0.0
                        if self.config.gamma_redundancy > 0.0 and sel:
                            soft_red = self.config.gamma_redundancy * max(
                                _jaccard_sim(text_terms, terms_by_id[s]) for s in sel
                            )
                        else:
                            soft_red = 0.0
                    risk_pen = (
                        self.config.risk_penalty_weight * residual_risk_by_id.get(eid, 0.0)
                        if (residual_risk_by_id is not None and self.config.risk_penalty_weight > 0.0)
                        else 0.0
                    )
                    gain = rank_score + new_cov + indep_bonus - redundancy_pen - soft_red - risk_pen
                    if (
                        self.config.min_gain_threshold is not None
                        and gain < self.config.min_gain_threshold
                    ):
                        continue
                    if gain > best_gain:
                        best_gain = gain
                        best_inst = inst
                if best_inst is None:
                    break
                eid = best_inst.evidence_id
                sel.append(eid)
                sel_set.add(eid)
                toks += tok_by_id[eid]
                cov |= terms_by_id[eid] & q_terms
                seen_g.add(origin_groups.get(eid, -1))
                remaining.remove(best_inst)
            return sel

        def _symmetric_repair(sel: list[UUID]) -> list[UUID]:
            if not self.config.preserve_conflicts:
                return sel
            repaired = list(sel)
            sel_set = set(repaired)
            toks = sum(tok_by_id[eid] for eid in repaired)
            for a, b in canon_pairs:
                if a in sel_set and b not in sel_set:
                    tb = tok_by_id[b]
                    if toks + tb <= self.config.max_tokens:
                        repaired.append(b)
                        sel_set.add(b)
                        toks += tb
                elif b in sel_set and a not in sel_set:
                    ta = tok_by_id[a]
                    if toks + ta <= self.config.max_tokens:
                        repaired.append(a)
                        sel_set.add(a)
                        toks += ta
            return repaired

        def _score_set(sel: list[UUID]) -> float:
            if not sel:
                return 0.0
            ordered = sorted(
                sel,
                key=lambda eid: (
                    inst_by_id[eid].retrieval_rank
                    if inst_by_id[eid].retrieval_rank is not None
                    else 10**6,
                    str(eid),
                ),
            )
            rank_sum = sum(
                1.0 / (1.0 + (inst_by_id[eid].retrieval_rank if inst_by_id[eid].retrieval_rank is not None else 10))
                for eid in ordered
            )
            union_cov: set[str] = set()
            all_sel_terms: set[str] = set()
            groups_seen: set[int] = set()
            repeated_pen_units = 0.0
            red_agg = 0.0
            prior: list[UUID] = []
            for eid in ordered:
                union_cov |= terms_by_id[eid] & q_terms
                grp = origin_groups.get(eid, -1)
                max_sim_p = (
                    max(_jaccard_sim(terms_by_id[eid], terms_by_id[p]) for p in prior)
                    if prior
                    else 0.0
                )
                if grp in groups_seen:
                    if self.config.enable_novelty_relief and prior:
                        nov = compute_lexical_novelty(
                            terms_by_id[eid],
                            all_sel_terms,
                            q_terms,
                            max_sim_p,
                            self.config.novelty_rho,
                        )
                        repeated_pen_units += 1.0 - nov
                    else:
                        repeated_pen_units += 1.0
                else:
                    groups_seen.add(grp)
                if prior and self.config.gamma_redundancy > 0.0:
                    red_agg += max_sim_p
                all_sel_terms |= terms_by_id[eid]
                prior.append(eid)

            cov_norm = len(union_cov) / max(1, len(q_terms)) if q_terms else 1.0
            if self.config.selection_mode == "fixed_budget":
                indep_term = 0.0
                rep_term = 0.0
                red_term = 0.0
            else:
                indep_term = (
                    eff_beta * len(groups_seen)
                    if self.config.enable_corroboration_bonus
                    else 0.0
                )
                rep_term = (
                    eff_lambda * repeated_pen_units
                    if self.config.enable_source_dependence_discounting
                    else 0.0
                )
                red_term = self.config.gamma_redundancy * red_agg

            sel_set = set(ordered)
            retained_pairs = sum(1 for a, b in canon_pairs if a in sel_set and b in sel_set)
            pair_term = (
                self.config.eta_conflict_pair * retained_pairs
                if self.config.preserve_conflicts
                else 0.0
            )
            risk_sum = (
                sum(
                    self.config.risk_penalty_weight * residual_risk_by_id.get(eid, 0.0)
                    for eid in ordered
                )
                if (residual_risk_by_id is not None and self.config.risk_penalty_weight > 0.0)
                else 0.0
            )
            return rank_sum + cov_norm + indep_term - rep_term - red_term + pair_term - risk_sum

        candidates: list[list[UUID]] = [_symmetric_repair(_greedy_fill([]))]
        if self.config.preserve_conflicts and self.config.selection_mode == "adaptive":
            for a, b in canon_pairs[:16]:
                if tok_by_id[a] + tok_by_id[b] <= self.config.max_tokens:
                    candidates.append(_symmetric_repair(_greedy_fill([a, b])))

        best_selected = max(candidates, key=_score_set)
        best_utility = _score_set(best_selected)
        selected_set = set(best_selected)
        not_selected = [eid for eid in evidence_ids if eid not in selected_set]

        final_tokens = sum(tok_by_id[eid] for eid in best_selected)
        final_groups = {origin_groups.get(eid, -1) for eid in best_selected}
        final_cov: set[str] = set()
        for eid in best_selected:
            final_cov |= terms_by_id[eid] & q_terms
        coverage_score = len(final_cov) / max(1, len(q_terms)) if q_terms else 1.0
        preserved_conflicts = [
            (a, b) for a, b in canon_pairs if a in selected_set and b in selected_set
        ]
        is_sufficient = len(best_selected) > 0 and coverage_score >= self.config.min_claim_coverage
        reason = (
            "Sufficient independent evidence selected."
            if is_sufficient
            else f"Insufficient claim coverage ({coverage_score:.2f} < {self.config.min_claim_coverage:.2f})."
        )
        return OptimizedEvidenceSet(
            query_id=query_id,
            selected_evidence_ids=best_selected,
            not_selected_evidence_ids=not_selected,
            independent_source_count=len(final_groups),
            claim_coverage_score=round(coverage_score, 4),
            utility_score=round(best_utility, 4),
            conflicts_preserved=preserved_conflicts,
            is_sufficient=is_sufficient,
            sufficiency_reason=reason,
            total_tokens=final_tokens,
        )
