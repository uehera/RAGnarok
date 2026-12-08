"""
Canonical RAES Enforcement Telemetry & Safe Error Sanitization Helpers.

Single source of truth for API, CLI, and REPL observability without exposing
document contents, credentials, internal database paths, or raw exceptions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ragnarok.core.exceptions import RaesEnforcementError

if TYPE_CHECKING:
    from ragnarok.core.config import AppConfig
    from ragnarok.gateway.contract import GatewayEvidenceBundle, GenerationGatewayResult
    from ragnarok.raes.orchestrator import RaesExecutionResult

_SAFE_ERROR_MESSAGES: dict[str, str] = {
    "RAES_UNAVAILABLE": "Security enforcement service is unavailable.",
    "RAES_POLICY_FAILURE": "Security eligibility policy evaluation failed.",
    "RAES_FALLBACK_BLOCKED": "Security enforcement failed and fallback is disallowed.",
    "GATEWAY_SECURITY_VIOLATION": "Evidence failed gateway security verification.",
    "GENERATION_FAILED": "Generation failed due to an internal error.",
}


def sanitize_error_code_and_message(exc: Exception) -> tuple[str, str]:
    """Maps an exception to a stable, non-sensitive error code and generic message."""
    if isinstance(exc, RaesEnforcementError):
        code = exc.code if exc.code in _SAFE_ERROR_MESSAGES else "RAES_UNAVAILABLE"
        return code, _SAFE_ERROR_MESSAGES[code]

    # Avoid importing GatewaySecurityViolation at module import time
    if type(exc).__name__ in ("GatewaySecurityError", "GatewaySecurityViolation"):
        code = "GATEWAY_SECURITY_VIOLATION"
        return code, _SAFE_ERROR_MESSAGES[code]

    return "GENERATION_FAILED", _SAFE_ERROR_MESSAGES["GENERATION_FAILED"]


def build_raes_telemetry_from_result(
    config: AppConfig,
    raes_res: RaesExecutionResult,
) -> dict[str, Any]:
    """Builds canonical RAES telemetry directly from a completed RaesExecutionResult."""
    decisions = raes_res.decisions.values()
    not_selected_cnt = sum(1 for d in decisions if d.state == "NOT_SELECTED")
    admitted_cnt = sum(1 for d in decisions if d.state in ("ADMITTED", "NOT_SELECTED"))
    rejected_cnt = sum(1 for d in decisions if d.state == "REJECTED")
    escalated_cnt = sum(1 for d in decisions if d.state == "ESCALATED")
    selected_cnt = len(raes_res.optimized.selected_evidence_ids)

    mandatory_degraded = any(
        raes_res.assessor_statuses.get(a) == "DEGRADED" for a in ("PRA", "IRA", "InRA")
    )
    enforcement_status = "RAES_DEGRADED" if mandatory_degraded else "RAES_ENFORCED"

    return {
        "security_mode": config.raes.security_mode.value,
        "enforcement_status": enforcement_status,
        "raes_enabled": True,
        "raes_verified": bool(raes_res.gateway_bundle.raes_verified),
        "fallback_used": False,
        "failure_code": None,
        "assessor_statuses": dict(raes_res.assessor_statuses),
        "admitted_count": admitted_cnt,
        "selected_count": selected_cnt,
        "not_selected_count": not_selected_cnt,
        "rejected_count": rejected_cnt,
        "escalated_count": escalated_cnt,
        "registry_verification": "PENDING",
        "model_execution": dict(raes_res.model_execution_metadata),
        # Preserved nested sections for existing UI consumers
        "security_eligibility": {
            "admitted": sum(1 for d in decisions if d.state == "ADMITTED"),
            "rejected": rejected_cnt,
            "escalated": escalated_cnt,
            "not_selected": not_selected_cnt,
        },
        "independent_corroboration": {
            "independent_source_count": raes_res.optimized.independent_source_count,
            "graph_edges": len(raes_res.graph.edges),
            "conflicts_preserved": len(raes_res.optimized.conflicts_preserved),
        },
        "evidence_utility": {
            "claim_coverage_score": raes_res.optimized.claim_coverage_score,
            "utility_score": raes_res.optimized.utility_score,
            "is_sufficient": raes_res.optimized.is_sufficient,
            "sufficiency_reason": raes_res.optimized.sufficiency_reason,
        },
    }


def build_fallback_telemetry(config: AppConfig, *, failure_code: str) -> dict[str, Any]:
    """Builds canonical telemetry for an explicitly authorized NORMAL-mode fallback."""
    return {
        "security_mode": config.raes.security_mode.value,
        "enforcement_status": "FALLBACK_UNVERIFIED",
        "raes_enabled": True,
        "raes_verified": False,
        "fallback_used": True,
        "failure_code": failure_code,
        "assessor_statuses": None,
        "admitted_count": None,
        "selected_count": None,
        "not_selected_count": None,
        "rejected_count": None,
        "escalated_count": None,
        "registry_verification": "UNVERIFIED",
    }


def build_non_raes_telemetry(config: AppConfig) -> dict[str, Any]:
    """Builds canonical telemetry when RAES is intentionally disabled."""
    return {
        "security_mode": config.raes.security_mode.value,
        "enforcement_status": "NON_RAES",
        "raes_enabled": False,
        "raes_verified": False,
        "fallback_used": False,
        "failure_code": None,
        "assessor_statuses": None,
        "admitted_count": None,
        "selected_count": None,
        "not_selected_count": None,
        "rejected_count": None,
        "escalated_count": None,
        "registry_verification": "UNVERIFIED",
    }


def enrich_telemetry_with_gateway(
    telemetry: dict[str, Any] | None,
    *,
    config: AppConfig,
    bundle: GatewayEvidenceBundle,
    gw_res: GenerationGatewayResult,
) -> dict[str, Any]:
    """Updates canonical telemetry with actual gateway verification results."""
    if telemetry is None:
        base = (
            build_non_raes_telemetry(config)
            if not config.raes.enabled
            else {
                "security_mode": config.raes.security_mode.value,
                "enforcement_status": "RAES_ENFORCED" if bundle.raes_verified else "NON_RAES",
                "raes_enabled": config.raes.enabled,
                "raes_verified": bool(bundle.raes_verified),
                "fallback_used": False,
                "failure_code": None,
                "assessor_statuses": None,
                "admitted_count": None,
                "selected_count": len([i for i in bundle.items if i.selected]),
                "not_selected_count": None,
                "rejected_count": None,
                "escalated_count": None,
                "registry_verification": "PENDING",
            }
        )
    else:
        base = dict(telemetry)

    if not bundle.items:
        reg_status = "SKIPPED_EMPTY"
    elif bundle.raes_verified and gw_res.version_valid_all:
        reg_status = "VERIFIED"
    else:
        reg_status = "UNVERIFIED"

    base["raes_verified"] = bool(bundle.raes_verified)
    base["registry_verification"] = reg_status
    base["snapshot_hash_prefix"] = (
        bundle.version_snapshot_hash[:12] if bundle.version_snapshot_hash else None
    )
    base["j10_enabled"] = bool(config.raes.models.j10.enabled)
    base["c09_enabled"] = bool(config.raes.models.c09.enabled)
    if not bundle.raes_verified and base.get("enforcement_status") in (
        "RAES_ENFORCED",
        "RAES_DEGRADED",
    ):
        base["enforcement_status"] = (
            "FALLBACK_UNVERIFIED" if base.get("fallback_used") else "NON_RAES"
        )
    return base


def format_raes_audit_summary(telemetry: dict[str, Any] | None) -> str:
    """Formats a concise, non-sensitive 1-line RAES enforcement summary for CLI/REPL."""
    if not telemetry:
        return "status=UNAVAILABLE"
    mode = telemetry.get("security_mode", "unknown")
    status = telemetry.get("enforcement_status", "UNKNOWN")
    verified = telemetry.get("raes_verified", False)
    fallback = telemetry.get("fallback_used", False)
    reg = telemetry.get("registry_verification", "UNAVAILABLE")
    parts = [
        f"mode={mode}",
        f"status={status}",
        f"verified={verified}",
        f"fallback={fallback}",
        f"registry={reg}",
    ]
    if telemetry.get("admitted_count") is not None:
        parts.append(
            f"counts(admitted={telemetry.get('admitted_count')},"
            f"selected={telemetry.get('selected_count')},"
            f"rejected={telemetry.get('rejected_count')},"
            f"escalated={telemetry.get('escalated_count')})"
        )
    statuses = telemetry.get("assessor_statuses")
    if isinstance(statuses, dict) and statuses:
        degraded = [k for k, v in statuses.items() if v == "DEGRADED"]
        if degraded:
            parts.append(f"degraded={','.join(sorted(degraded))}")
    if telemetry.get("snapshot_hash_prefix"):
        parts.append(f"snapshot={telemetry['snapshot_hash_prefix']}")
    return ", ".join(parts)
