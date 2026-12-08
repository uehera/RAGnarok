"""
Universal Generation Gateway Data Contracts.
"""

from __future__ import annotations

import hashlib
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from ragnarok.context.contract import AssembledContextPayload, ContextBlock
from ragnarok.evidence.registry import compute_normalized_passage_hash
from ragnarok.generation.contract import GenerationResponse


class GatewaySecurityError(RuntimeError):
    """Raised when unscreened, unadmitted, unselected, or version-invalid evidence reaches the Gateway."""


GatewaySecurityViolation = GatewaySecurityError


class GatewayEvidenceItem(BaseModel):
    """Represents a single evidence item bound for generation with explicit eligibility & version flags."""

    instance_id: UUID = Field(default_factory=uuid4)
    evidence_id: UUID
    content_version: int = Field(default=1, ge=1)
    normalized_passage_hash: str
    admitted: bool = Field(default=True)
    selected: bool = Field(default=True)
    version_valid: bool = Field(default=True)


def compute_evidence_snapshot_hash(
    items: list[GatewayEvidenceItem],
    context_blocks: list[ContextBlock] | None = None,
) -> str:
    """Computes a deterministic SHA-256 digest over ordered evidence items and context blocks."""
    parts: list[str] = [
        f"item:{idx}:{item.evidence_id}:{item.content_version}:"
        f"{item.normalized_passage_hash}:{int(item.admitted)}:{int(item.selected)}"
        for idx, item in enumerate(items)
    ]
    if context_blocks is not None:
        parts.extend(
            f"blk:{idx}:{block.parent_chunk_id}:{compute_normalized_passage_hash(block.content)}"
            for idx, block in enumerate(context_blocks)
        )
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


class GatewayEvidenceBundle(BaseModel):
    """Evidence bundle passed into the Universal Generation Gateway (unverified by default)."""

    query_id: UUID = Field(default_factory=uuid4)
    context_payload: AssembledContextPayload
    items: list[GatewayEvidenceItem] = Field(default_factory=list)
    version_snapshot_hash: str = ""
    raes_verified: bool = False

    @classmethod
    def create_raes_verified(
        cls,
        *,
        query_id: UUID,
        context_payload: AssembledContextPayload,
        items: list[GatewayEvidenceItem],
        version_snapshot_hash: str = "",
    ) -> GatewayEvidenceBundle:
        """Explicit factory reserved for successful RaesPipeline execution."""
        snapshot_hash = version_snapshot_hash or compute_evidence_snapshot_hash(
            items, context_payload.context_blocks
        )
        return cls(
            query_id=query_id,
            context_payload=context_payload,
            items=items,
            version_snapshot_hash=snapshot_hash,
            raes_verified=True,
        )


class GenerationGatewayRequest(BaseModel):
    """Unified request contract for all sync, streaming, API, CLI, and direct generation paths."""

    query: str
    mode: Literal["grounded_rag", "direct_parametric"] = "grounded_rag"
    evidence_bundle: GatewayEvidenceBundle | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    stream: bool = True
    render_live: bool = False
    allow_unverified_context: bool = False


class GenerationGatewayResult(BaseModel):
    """Unified response contract returned by the Universal Generation Gateway."""

    response: GenerationResponse
    mode: Literal["grounded_rag", "direct_parametric"]
    verified_item_count: int = 0
    admitted_all: bool = True
    version_valid_all: bool = True
