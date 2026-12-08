"""
Universal Generation Gateway Subsystem.

Enforces the target invariant across all API, CLI, streaming, non-streaming,
and direct generation paths:
Every external evidence item entering generation must be admitted, selected, and version-valid.
"""

from ragnarok.gateway.contract import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GatewaySecurityError,
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    GenerationGatewayResult,
)
from ragnarok.gateway.service import (
    UniversalGenerationGateway,
    get_active_evidence_registry,
    resolve_gateway_bundle_and_registry,
)

__all__ = [
    "GatewayEvidenceBundle",
    "GatewayEvidenceItem",
    "GatewaySecurityError",
    "GatewaySecurityViolation",
    "GenerationGatewayRequest",
    "GenerationGatewayResult",
    "UniversalGenerationGateway",
    "get_active_evidence_registry",
    "resolve_gateway_bundle_and_registry",
]
