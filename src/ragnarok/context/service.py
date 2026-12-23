"""
Context Management Orchestration Service.

Integrates parent context expansion, token budgeting, and structured prompt formatting
into a unified pipeline service with explicit dependency injection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from ragnarok.context.budget import TokenBudgetEngine
from ragnarok.context.contract import AssembledContextPayload
from ragnarok.context.expansion import ParentContextExpander, ParentLookupProtocol
from ragnarok.context.formatter import ContextFormatter
from ragnarok.core.config import ContextManagementConfig, GuardrailsConfig
from ragnarok.ingestion.chunker import TokenCounterProtocol
from ragnarok.retrieval.contract import ChildResultCandidate

if TYPE_CHECKING:
    from ragnarok.guardrails.context_guard import ContextSecurityGuard

logger = structlog.get_logger(__name__)


def deduplicate_near_duplicate_parents(
    parents: list[Any],
    jaccard_threshold: float = 0.85,
) -> list[Any]:
    """Suppress near-duplicate parents (>=85% token overlap) to preserve budget for novel facts."""
    if len(parents) <= 1:
        return parents
    kept = []
    kept_sets: list[set[str]] = []
    for p in parents:
        tokens = set(p.content.lower().split())
        if not tokens:
            continue
        is_dup = False
        for prev in kept_sets:
            union_len = len(tokens | prev)
            if union_len > 0 and (len(tokens & prev) / union_len) >= jaccard_threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(p)
            kept_sets.append(tokens)
    return kept


def order_lost_in_middle(
    parents: list[Any],
    token_counts: list[int],
) -> tuple[list[Any], list[int]]:
    """
    Reorder ranked parents as [0, 2, 4, ..., 3, 1] so highest-relevance evidence
    sits at the start and end of the context window where LLMs attend best.
    """
    if len(parents) <= 2:
        return parents, token_counts
    front = []
    back = []
    for idx, pair in enumerate(zip(parents, token_counts, strict=True)):
        if idx % 2 == 0:
            front.append(pair)
        else:
            back.append(pair)
    combined = front + list(reversed(back))
    return [p for p, _ in combined], [t for _, t in combined]


class ContextManagementService:
    """
    High-level service orchestrating Phase 5: Parent Context Expansion & Context Management.
    """

    def __init__(
        self,
        expander: ParentContextExpander,
        budget_engine: TokenBudgetEngine,
        formatter: ContextFormatter | None = None,
        context_guard: ContextSecurityGuard | None = None,
        optimize_context: bool = False,
    ) -> None:
        self.expander = expander
        self.budget_engine = budget_engine
        self.formatter = formatter if formatter is not None else ContextFormatter()
        self.context_guard = context_guard
        self.optimize_context = optimize_context

    @classmethod
    def from_config(
        cls,
        parent_lookup: ParentLookupProtocol,
        config: ContextManagementConfig | None = None,
        token_counter: TokenCounterProtocol | None = None,
        guardrails_config: GuardrailsConfig | None = None,
        optimize_context: bool = False,
    ) -> ContextManagementService:
        """Factory method constructing ContextManagementService from configuration."""
        cfg = config if config is not None else ContextManagementConfig()
        expander = ParentContextExpander(parent_lookup=parent_lookup)
        budget_engine = TokenBudgetEngine(
            max_tokens=cfg.max_tokens,
            token_counter=token_counter,
            allow_backfill=optimize_context,
            truncate_oversize_first=optimize_context,
        )
        formatter = ContextFormatter()
        context_guard: ContextSecurityGuard | None = None
        if guardrails_config and guardrails_config.enable_context_screening:
            from ragnarok.guardrails.context_guard import ContextSecurityGuard

            context_guard = ContextSecurityGuard(
                config=guardrails_config,
                action=guardrails_config.context_screening_action,
            )
        return cls(
            expander=expander,
            budget_engine=budget_engine,
            formatter=formatter,
            context_guard=context_guard,
            optimize_context=optimize_context,
        )

    def build_context(
        self,
        candidates: list[ChildResultCandidate],
        target_doc: str | None = None,
    ) -> AssembledContextPayload:
        """
        Executes the full context management pipeline for top-K retrieval candidates:
        1. Expands and deduplicates parent context blocks.
        2. Applies in-flight context security screening (Surface 2.5).
        3. Applies greedy rank-ordered token budgeting.
        4. Formats blocks into delimited source text and generates provenance mappings.
        """
        logger.info(
            "Starting context management assembly",
            input_candidates=len(candidates),
            target_doc=target_doc,
        )

        expanded_parents = self.expander.expand(candidates, target_doc=target_doc)

        screened_threats: list[str] = []
        dropped_count = 0
        if self.context_guard is not None:
            expanded_parents, screening_result = self.context_guard.screen_parents(expanded_parents)
            screened_threats = screening_result.threats_detected
            dropped_count = screening_result.dropped_candidates

        if self.optimize_context:
            expanded_parents = deduplicate_near_duplicate_parents(expanded_parents)

        budget_result = self.budget_engine.apply_budget(expanded_parents)
        selected_parents = budget_result.selected_parents
        token_counts = budget_result.token_counts
        if self.optimize_context:
            selected_parents, token_counts = order_lost_in_middle(selected_parents, token_counts)

        payload = self.formatter.format(
            selected_parents=selected_parents,
            omitted_parents=budget_result.omitted_parents,
            max_tokens_budget=self.budget_engine.max_tokens,
            total_tokens=budget_result.total_tokens,
            token_counts=token_counts,
        )
        payload.screened_threats = screened_threats
        payload.dropped_parents_count = dropped_count

        logger.info(
            "Context management assembly complete",
            selected_parents=payload.selected_parent_count,
            omitted_parents=payload.omitted_parent_count,
            total_tokens=payload.total_tokens,
            dropped_threats=dropped_count,
        )
        return payload
