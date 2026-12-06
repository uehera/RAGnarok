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

from uuid import UUID

from ragnarok.evidence.contract import EvidenceInstance
from ragnarok.graph.contract import EvidenceGraph
from ragnarok.optimizer.contract import OptimizedEvidenceSet, OptimizerConfig


def _query_terms(query: str) -> set[str]:
    return {w.strip(".,;:?!'\"()[]{}").lower() for w in query.split() if len(w) > 2}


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
    ) -> OptimizedEvidenceSet:
        if not admitted_instances:
            return OptimizedEvidenceSet(
                query_id=query_id,
                is_sufficient=False,
                sufficiency_reason="No admitted evidence available after security eligibility screening.",
            )

        q_terms = _query_terms(query)
        evidence_ids = [inst.evidence_id for inst in admitted_instances]
        origin_groups = graph.independent_support_groups(evidence_ids)
        contra_pairs = graph.contradicting_pairs()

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
                total_utility += 1.0 / (1.0 + (inst.retrieval_rank or 10))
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

                    text_terms = _query_terms(contents.get(inst.evidence_id, ""))
                    new_coverage = len((text_terms & q_terms) - covered_terms) / max(
                        1, len(q_terms)
                    )
                    rank_score = 1.0 / (1.0 + (inst.retrieval_rank or 10))
                    grp = origin_groups.get(inst.evidence_id, -1)
                    if self.config.selection_mode == "fixed_budget":
                        indep_bonus = 0.0
                        redundancy_pen = 0.0
                    else:
                        indep_bonus = (
                            self.config.independence_bonus
                            if (self.config.enable_corroboration_bonus and grp not in seen_groups)
                            else 0.0
                        )
                        redundancy_pen = (
                            self.config.redundancy_penalty
                            if (
                                self.config.enable_source_dependence_discounting
                                and grp in seen_groups
                            )
                            else 0.0
                        )

                    gain = rank_score + new_coverage + indep_bonus - redundancy_pen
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
