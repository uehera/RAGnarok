"""
Universal Generation Gateway Data Contracts.
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from ragnarok.context.contract import AssembledContextPayload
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


class GatewayEvidenceBundle(BaseModel):
    """Verified evidence bundle passed into the Universal Generation Gateway."""

    query_id: UUID = Field(default_factory=uuid4)
    context_payload: AssembledContextPayload
    items: list[GatewayEvidenceItem] = Field(default_factory=list)
    version_snapshot_hash: str = ""


class GenerationGatewayRequest(BaseModel):
    """Unified request contract for all sync, streaming, API, CLI, and direct generation paths."""

    query: str
    mode: Literal["grounded_rag", "direct_parametric"] = "grounded_rag"
    evidence_bundle: GatewayEvidenceBundle | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    stream: bool = True
    render_live: bool = False


class GenerationGatewayResult(BaseModel):
    """Unified response contract returned by the Universal Generation Gateway."""

    response: GenerationResponse
    mode: Literal["grounded_rag", "direct_parametric"]
    verified_item_count: int = 0
    admitted_all: bool = True
    version_valid_all: bool = True
