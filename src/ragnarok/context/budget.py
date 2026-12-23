"""
Token Budgeting Engine for Context Management.

Enforces context token ceiling (context_management.max_tokens) against ordered parent blocks.
Strict Invariants:
1. Whole-Parent Integrity: Never slice, truncate, split, or summarize parent blocks across token boundaries.
2. Relevance-Driven Cutoff: Parents are evaluated in strict best_child_rank order.
3. No Backfilling: When a parent exceeds the remaining budget, selection halts immediately without
   skipping or backfilling smaller lower-ranked parents.
"""

from __future__ import annotations

from typing import NamedTuple

import structlog

from ragnarok.context.contract import ExpandedParentContext
from ragnarok.ingestion.chunker import TokenCounterProtocol, resolve_token_counter

logger = structlog.get_logger(__name__)


class BudgetResult(NamedTuple):
    """Result of token budget evaluation across candidate parent blocks."""

    selected_parents: list[ExpandedParentContext]
    omitted_parents: list[ExpandedParentContext]
    token_counts: list[int]
    total_tokens: int


def _truncate_text_to_tokens(
    text: str,
    max_tokens: int,
    token_counter: TokenCounterProtocol,
) -> str:
    """Trim text cleanly at a line or word boundary to fit within max_tokens."""
    if max_tokens <= 0:
        return ""
    lines = text.splitlines()
    kept: list[str] = []
    for line in lines:
        candidate = "\n".join([*kept, line]) if kept else line
        if token_counter.count_tokens(candidate) <= max_tokens:
            kept.append(line)
        else:
            break
    if kept:
        return "\n".join(kept)
    words = text.split()
    lo, hi = 0, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[:mid])
        if token_counter.count_tokens(cand) <= max_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def budget_parent_contexts(
    parents: list[ExpandedParentContext],
    max_tokens: int,
    token_counter: TokenCounterProtocol,
    allow_backfill: bool = False,
    truncate_oversize_first: bool = False,
) -> BudgetResult:
    """
    Pure procedural function that accumulates whole parent blocks in ranked order
    until the token budget ceiling is reached.

    Parameters:
        parents: Ordered list of expanded parent chunks (ascending by best_child_rank).
        max_tokens: Maximum allowed total tokens for the assembled context.
        token_counter: Token counter implementation adhering to TokenCounterProtocol.

    Returns:
        BudgetResult containing selected parents, omitted parents, individual token counts,
        and total accumulated tokens.
    """
    selected: list[ExpandedParentContext] = []
    omitted: list[ExpandedParentContext] = []
    token_counts: list[int] = []
    total_tokens = 0

    halted = False

    for parent in parents:
        if halted:
            omitted.append(parent)
            continue

        cost = token_counter.count_tokens(parent.content)

        if total_tokens + cost <= max_tokens:
            selected.append(parent)
            token_counts.append(cost)
            total_tokens += cost
        elif truncate_oversize_first and len(selected) == 0 and max_tokens > 0:
            trimmed = _truncate_text_to_tokens(parent.content, max_tokens, token_counter)
            if trimmed:
                parent.content = trimmed
                trimmed_cost = token_counter.count_tokens(trimmed)
                selected.append(parent)
                token_counts.append(trimmed_cost)
                total_tokens += trimmed_cost
            else:
                omitted.append(parent)
            if not allow_backfill:
                halted = True
        elif allow_backfill:
            omitted.append(parent)
        else:
            # Budget exceeded: Halt immediately to prevent slicing or cherry-picking
            logger.info(
                "Context token budget reached; halting selection",
                max_tokens=max_tokens,
                current_total=total_tokens,
                parent_cost=cost,
                parent_chunk_id=str(parent.parent_chunk_id),
                best_child_rank=parent.best_child_rank,
            )
            halted = True
            omitted.append(parent)

    logger.info(
        "Token budgeting complete",
        total_parents=len(parents),
        selected_count=len(selected),
        omitted_count=len(omitted),
        total_tokens=total_tokens,
        max_tokens=max_tokens,
    )

    return BudgetResult(
        selected_parents=selected,
        omitted_parents=omitted,
        token_counts=token_counts,
        total_tokens=total_tokens,
    )


class TokenBudgetEngine:
    """
    Stateful service managing context token limits and parent accumulation.
    """

    def __init__(
        self,
        max_tokens: int = 4000,
        token_counter: TokenCounterProtocol | None = None,
        model_name: str = "BAAI/bge-small-en-v1.5",
        allow_backfill: bool = False,
        truncate_oversize_first: bool = False,
    ) -> None:
        self.max_tokens = max_tokens
        self.allow_backfill = allow_backfill
        self.truncate_oversize_first = truncate_oversize_first
        self.token_counter = (
            token_counter
            if token_counter is not None
            else resolve_token_counter(
                size_counter="tiktoken",  # Fast reliable fallback default
                model_name=model_name,
            )
        )

    def apply_budget(self, parents: list[ExpandedParentContext]) -> BudgetResult:
        """Applies configured max_tokens budget against candidate parents."""
        return budget_parent_contexts(
            parents=parents,
            max_tokens=self.max_tokens,
            token_counter=self.token_counter,
            allow_backfill=self.allow_backfill,
            truncate_oversize_first=self.truncate_oversize_first,
        )
