"""
Canonical RAES Enforcement Telemetry & Safe Error Sanitization Helpers.

Single source of truth for API, CLI, and REPL observability without exposing
document contents, credentials, internal database paths, or raw exceptions.
"""

from __future__ import annotations

import asyncio
import math
import threading
from collections import deque
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ragnarok.core.exceptions import RaesEnforcementError

if TYPE_CHECKING:
    from ragnarok.core.config import AppConfig
    from ragnarok.gateway.contract import GatewayEvidenceBundle, GenerationGatewayResult
    from ragnarok.raes.orchestrator import RaesExecutionResult

_SAFE_ERROR_MESSAGES: dict[str, str] = {
    "RAES_UNAVAILABLE": "A response could not be generated because the retrieved evidence did not satisfy security requirements.",
    "RAES_POLICY_FAILURE": "A response could not be generated because the retrieved evidence did not satisfy security requirements.",
    "RAES_FALLBACK_BLOCKED": "A response could not be generated because the retrieved evidence did not satisfy security requirements.",
    "SECURITY_WITHHELD": "A response could not be generated because the retrieved evidence did not satisfy security requirements.",
    "GATEWAY_SECURITY_VIOLATION": "Evidence integrity verification failed. Response generation was blocked.",
    "EVIDENCE_INTEGRITY_FAILED": "Evidence integrity verification failed. Response generation was blocked.",
    "PROVIDER_AUTH_FAILED": "Provider authentication failed. Check your API credentials.",
    "RATE_LIMIT_EXCEEDED": "Provider request limit reached. Please try again shortly.",
    "PROVIDER_CONNECTION_FAILED": "Unable to connect to the generation service.",
    "REQUEST_TIMEOUT": "The request exceeded the allowed processing time.",
    "NO_RELEVANT_EVIDENCE": "No relevant information was found in the indexed documents.",
    "PARSING_FAILED": "The document could not be processed.",
    "INDEXING_FAILED": "Document indexing failed. View details for more information.",
    "QUARANTINED_DOCUMENT": "Document isolated due to detected security risks.",
    "GENERATION_FAILED": "Unable to generate a response. Please try again.",
    "UNEXPECTED_ERROR": "An unexpected error occurred. View details or try again.",
}

_ERROR_RECOVERY_META: dict[str, tuple[bool, str]] = {
    "PROVIDER_AUTH_FAILED": (False, "Check your provider API key in .env and restart or retry."),
    "RATE_LIMIT_EXCEEDED": (True, "Wait a few seconds for provider rate limits to reset, then retry."),
    "PROVIDER_CONNECTION_FAILED": (True, "Verify network access or local model runner availability."),
    "REQUEST_TIMEOUT": (True, "Retry with a shorter query or smaller context budget."),
    "GENERATION_FAILED": (True, "Retry the request or verify generation provider status."),
    "UNEXPECTED_ERROR": (True, "Inspect technical details or retry the request."),
    "RAES_UNAVAILABLE": (False, "Verify RAES-OPT model readiness in Metrics or run 'rag doctor'."),
    "RAES_POLICY_FAILURE": (False, "Review retrieved passage security status in the Evidence panel."),
    "RAES_FALLBACK_BLOCKED": (False, "Fail-closed security policy blocked unscreened fallback."),
    "SECURITY_WITHHELD": (False, "Retrieved evidence did not pass security or grounding checks."),
    "GATEWAY_SECURITY_VIOLATION": (False, "Evidence failed query-bound registry or hash verification."),
    "EVIDENCE_INTEGRITY_FAILED": (False, "Reindex the document if content changed since ingestion."),
}


def sanitize_error_code_and_message(exc: Exception) -> tuple[str, str]:
    """Maps an exception to a stable, non-sensitive error code and user-facing message."""
    if isinstance(exc, RaesEnforcementError):
        code = exc.code if exc.code in _SAFE_ERROR_MESSAGES else "RAES_UNAVAILABLE"
        return code, _SAFE_ERROR_MESSAGES[code]

    exc_name = type(exc).__name__
    if exc_name in ("GatewaySecurityError", "GatewaySecurityViolation"):
        return "EVIDENCE_INTEGRITY_FAILED", _SAFE_ERROR_MESSAGES["EVIDENCE_INTEGRITY_FAILED"]

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "timeout" in str(exc).lower():
        return "REQUEST_TIMEOUT", _SAFE_ERROR_MESSAGES["REQUEST_TIMEOUT"]

    msg_lower = str(exc).lower()
    if any(tok in msg_lower for tok in ("401", "403", "authentication", "invalid api key", "unauthorized")):
        return "PROVIDER_AUTH_FAILED", _SAFE_ERROR_MESSAGES["PROVIDER_AUTH_FAILED"]
    if any(tok in msg_lower for tok in ("429", "rate limit", "too many requests")):
        return "RATE_LIMIT_EXCEEDED", _SAFE_ERROR_MESSAGES["RATE_LIMIT_EXCEEDED"]
    if isinstance(exc, ConnectionError) or any(
        tok in msg_lower for tok in ("connection", "connecterror", "503", "service unavailable", "dns")
    ):
        return "PROVIDER_CONNECTION_FAILED", _SAFE_ERROR_MESSAGES["PROVIDER_CONNECTION_FAILED"]

    if isinstance(exc, RuntimeError):
        return "GENERATION_FAILED", _SAFE_ERROR_MESSAGES["GENERATION_FAILED"]

    return "UNEXPECTED_ERROR", _SAFE_ERROR_MESSAGES["UNEXPECTED_ERROR"]


def build_sanitized_error_payload(exc: Exception, *, stage: str = "generation") -> dict[str, Any]:
    """Builds a sanitized, structured error payload for API/SSE responses."""
    code, message = sanitize_error_code_and_message(exc)
    retryable, recovery_hint = _ERROR_RECOVERY_META.get(
        code, (True, "Inspect details or try again.")
    )
    return {
        "type": "error",
        "code": code,
        "error_code": code,
        "message": message,
        "stage": stage,
        "retryable": retryable,
        "recovery_hint": recovery_hint,
    }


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


def _compute_latency_stats(samples: list[float]) -> dict[str, float | int | None]:
    """Compute latency percentiles from observed samples; returns None fields when empty."""
    if not samples:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    ordered = sorted(samples)
    n = len(ordered)
    p50_idx = min(n - 1, max(0, math.ceil(0.50 * n) - 1))
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "count": n,
        "mean_ms": round(sum(ordered) / n, 2),
        "p50_ms": round(ordered[p50_idx], 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "min_ms": round(ordered[0], 2),
        "max_ms": round(ordered[-1], 2),
    }


TERMINAL_OUTCOMES = (
    "completed",
    "input_guard_rejected",
    "raes_rejected",
    "gateway_rejected",
    "provider_failed",
    "cancelled",
    "internal_failed",
)


def get_metric_catalog() -> list[dict[str, str]]:
    """Canonical operational metric catalog for API, CLI, and Metrics UI."""
    return [
        {"id": "requests.received", "section": "request_lifecycle", "unit": "count", "scope": "process_local", "source": "API /query & /chat/stream", "unavailable_semantics": "0 observed", "description": "Total in-scope requests received by this process."},
        {"id": "requests.in_progress", "section": "request_lifecycle", "unit": "gauge", "scope": "process_local", "source": "API /query & /chat/stream", "unavailable_semantics": "0 observed", "description": "Requests currently executing in this process."},
        {"id": "requests.terminal_outcomes", "section": "request_lifecycle", "unit": "count", "scope": "process_local", "source": "API /query & /chat/stream", "unavailable_semantics": "0 observed", "description": "Mutually exclusive terminal outcomes (completed, input_guard_rejected, raes_rejected, gateway_rejected, provider_failed, cancelled, internal_failed)."},
        {"id": "requests.secondary_flags", "section": "guardrails", "unit": "count", "scope": "process_local", "source": "Pipeline + Gateway + OutputGuard", "unavailable_semantics": "0 observed", "description": "Independent secondary flags: empty_context_abstained, model_abstained, withheld, pii_redacted, fallback_unverified."},
        {"id": "latency.total_ms", "section": "performance", "unit": "ms", "scope": "process_local_rolling_500", "source": "API route timer", "unavailable_semantics": "None -> N/A when count=0", "description": "End-to-end request latency distribution (p50/p95/mean) over last 500 samples."},
        {"id": "latency.retrieval_ms", "section": "performance", "unit": "ms", "scope": "process_local_rolling_500", "source": "Retrieval pipeline", "unavailable_semantics": "None -> N/A when count=0", "description": "Hybrid/dense/lexical retrieval stage latency distribution."},
        {"id": "latency.rerank_ms", "section": "performance", "unit": "ms", "scope": "process_local_rolling_500", "source": "Cross-encoder reranker", "unavailable_semantics": "None -> N/A when count=0", "description": "Cross-encoder reranking stage latency distribution."},
        {"id": "latency.context_ms", "section": "performance", "unit": "ms", "scope": "process_local_rolling_500", "source": "Context + RAES-OPT", "unavailable_semantics": "None -> N/A when count=0", "description": "Context expansion + RAES-OPT screening/optimization latency."},
        {"id": "latency.generation_ms", "section": "performance", "unit": "ms", "scope": "process_local_rolling_500", "source": "UniversalGenerationGateway", "unavailable_semantics": "None -> N/A when count=0", "description": "Gateway-verified LLM generation latency distribution."},
        {"id": "raes.enforcement", "section": "raes_security", "unit": "count", "scope": "process_local", "source": "RAES-OPT orchestrator", "unavailable_semantics": "0 observed", "description": "Counts by enforcement_status (RAES_ENFORCED, RAES_DEGRADED, FALLBACK_UNVERIFIED, NON_RAES)."},
        {"id": "raes.decisions", "section": "raes_security", "unit": "count", "scope": "process_local", "source": "RAES-OPT eligibility", "unavailable_semantics": "0 observed", "description": "Cumulative evidence decisions (admitted, selected, not_selected, rejected, escalated)."},
        {"id": "raes.conflicts_preserved", "section": "evidence_optimization", "unit": "count", "scope": "process_local", "source": "EvidenceOptimizer", "unavailable_semantics": "0 observed", "description": "Total conflict pairs preserved and graph edges constructed."},
        {"id": "gateway.registry_verification", "section": "gateway", "unit": "count", "scope": "process_local", "source": "UniversalGenerationGateway", "unavailable_semantics": "0 observed", "description": "Gateway EvidenceRegistry verification outcomes (VERIFIED, UNVERIFIED, SKIPPED_EMPTY)."},
        {"id": "runtime.health", "section": "runtime_health", "unit": "state", "scope": "live_inspection", "source": "DuckDB + Index + RAES readiness", "unavailable_semantics": "None -> N/A (never 0)", "description": "Authoritative DuckDB status, corpus counts, BM25/Dense index readiness, and RAES-OPT readiness."},
    ]


class OperationalMetricsStore:
    """Thread-safe, process-local operational telemetry store with mutually exclusive terminal outcomes."""

    def __init__(self, *, max_samples: int = 500, max_recent: int = 20) -> None:
        self._lock = threading.Lock()
        self._max_samples = max_samples
        self._max_recent = max_recent
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._started_at_utc = datetime.now(UTC).isoformat()
            self._last_updated_utc: str | None = None
            self._requests_received = 0
            self._requests_in_progress = 0
            self._terminal_outcomes: dict[str, int] = dict.fromkeys(TERMINAL_OUTCOMES, 0)
            self._empty_context_abstained = 0
            self._model_abstained = 0
            self._requests_withheld = 0
            self._requests_fallback = 0
            self._strategy_counts: dict[str, int] = {}
            self._enforcement_counts: dict[str, int] = {}
            self._registry_counts: dict[str, int] = {}
            self._assessor_degraded_counts: dict[str, int] = {
                "PRA": 0,
                "IRA": 0,
                "InRA": 0,
                "CRA": 0,
            }
            self._admitted_total = 0
            self._selected_total = 0
            self._not_selected_total = 0
            self._rejected_total = 0
            self._escalated_total = 0
            self._conflicts_preserved_total = 0
            self._graph_edges_total = 0
            self._candidates_retrieved_total = 0
            self._parents_context_total = 0
            self._pii_redacted_requests = 0
            self._ungrounded_requests = 0
            self._total_ms: deque[float] = deque(maxlen=self._max_samples)
            self._retrieval_ms: deque[float] = deque(maxlen=self._max_samples)
            self._rerank_ms: deque[float] = deque(maxlen=self._max_samples)
            self._context_ms: deque[float] = deque(maxlen=self._max_samples)
            self._generation_ms: deque[float] = deque(maxlen=self._max_samples)
            self._recent_events: deque[dict[str, Any]] = deque(maxlen=self._max_recent)

    def begin_request(self) -> None:
        with self._lock:
            self._requests_received += 1
            self._requests_in_progress += 1

    def record_event(
        self,
        *,
        route: str,
        strategy: str | None = None,
        terminal_outcome: str | None = None,
        completed: bool = True,
        failed: bool = False,
        abstained: bool = False,
        empty_context_abstained: bool | None = None,
        model_abstained: bool = False,
        withheld: bool = False,
        pii_redacted: bool = False,
        is_grounded: bool | None = None,
        candidate_count: int = 0,
        parent_count: int = 0,
        timings: dict[str, float] | None = None,
        total_latency_ms: float | None = None,
        generation_latency_ms: float | None = None,
        raes_telemetry: dict[str, Any] | None = None,
        failure_code: str | None = None,
        from_in_progress: bool = False,
    ) -> None:
        now_utc = datetime.now(UTC).isoformat()
        if terminal_outcome is None:
            outcome = "completed" if (completed and not failed) else "internal_failed"
        else:
            outcome = terminal_outcome if terminal_outcome in self._terminal_outcomes else "internal_failed"

        is_empty_ctx = bool(abstained) if empty_context_abstained is None else bool(empty_context_abstained)

        with self._lock:
            self._last_updated_utc = now_utc
            if from_in_progress and self._requests_in_progress > 0:
                self._requests_in_progress -= 1
            else:
                self._requests_received += 1

            self._terminal_outcomes[outcome] += 1
            if is_empty_ctx:
                self._empty_context_abstained += 1
            if model_abstained:
                self._model_abstained += 1
            if withheld:
                self._requests_withheld += 1
            strat_key = (strategy or "unknown").lower()
            self._strategy_counts[strat_key] = self._strategy_counts.get(strat_key, 0) + 1
            if pii_redacted:
                self._pii_redacted_requests += 1
            if is_grounded is False and strat_key != "instant":
                self._ungrounded_requests += 1

            self._candidates_retrieved_total += max(0, int(candidate_count))
            self._parents_context_total += max(0, int(parent_count))

            if strat_key != "instant" and outcome not in ("input_guard_rejected", "cancelled"):
                if total_latency_ms is not None and total_latency_ms >= 0:
                    self._total_ms.append(float(total_latency_ms))
                if generation_latency_ms is not None and generation_latency_ms >= 0:
                    self._generation_ms.append(float(generation_latency_ms))
            if timings:
                for key, target in (
                    ("retrieval_ms", self._retrieval_ms),
                    ("rerank_ms", self._rerank_ms),
                    ("context_ms", self._context_ms),
                ):
                    val = timings.get(key)
                    if val is not None and val >= 0:
                        target.append(float(val))

            enf_status = "UNKNOWN"
            reg_status = "UNAVAILABLE"
            sel_cnt: int | None = None
            rej_cnt: int | None = None
            if isinstance(raes_telemetry, dict):
                enf_status = str(raes_telemetry.get("enforcement_status") or "UNKNOWN")
                self._enforcement_counts[enf_status] = (
                    self._enforcement_counts.get(enf_status, 0) + 1
                )
                reg_status = str(raes_telemetry.get("registry_verification") or "UNAVAILABLE")
                self._registry_counts[reg_status] = self._registry_counts.get(reg_status, 0) + 1
                if raes_telemetry.get("fallback_used"):
                    self._requests_fallback += 1

                admitted = raes_telemetry.get("admitted_count")
                selected = raes_telemetry.get("selected_count")
                not_sel = raes_telemetry.get("not_selected_count")
                rejected = raes_telemetry.get("rejected_count")
                escalated = raes_telemetry.get("escalated_count")
                if isinstance(admitted, int):
                    self._admitted_total += admitted
                if isinstance(selected, int):
                    self._selected_total += selected
                    sel_cnt = selected
                if isinstance(not_sel, int):
                    self._not_selected_total += not_sel
                if isinstance(rejected, int):
                    self._rejected_total += rejected
                    rej_cnt = rejected
                if isinstance(escalated, int):
                    self._escalated_total += escalated

                statuses = raes_telemetry.get("assessor_statuses")
                if isinstance(statuses, dict):
                    for assessor_name, status_val in statuses.items():
                        if status_val == "DEGRADED":
                            self._assessor_degraded_counts[assessor_name] = (
                                self._assessor_degraded_counts.get(assessor_name, 0) + 1
                            )

                indep = raes_telemetry.get("independent_corroboration")
                if isinstance(indep, dict):
                    if isinstance(indep.get("conflicts_preserved"), int):
                        self._conflicts_preserved_total += indep["conflicts_preserved"]
                    if isinstance(indep.get("graph_edges"), int):
                        self._graph_edges_total += indep["graph_edges"]

            self._recent_events.appendleft(
                {
                    "timestamp_utc": now_utc,
                    "route": route,
                    "strategy": strat_key,
                    "terminal_outcome": outcome,
                    "completed": outcome == "completed",
                    "abstained": bool(is_empty_ctx or model_abstained),
                    "withheld": bool(withheld),
                    "enforcement_status": enf_status,
                    "registry_verification": reg_status,
                    "selected_count": sel_cnt,
                    "rejected_count": rej_cnt,
                    "total_latency_ms": round(total_latency_ms, 2)
                    if total_latency_ms is not None
                    else None,
                    "failure_code": failure_code,
                }
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            failed_total = (
                self._terminal_outcomes["input_guard_rejected"]
                + self._terminal_outcomes["raes_rejected"]
                + self._terminal_outcomes["gateway_rejected"]
                + self._terminal_outcomes["provider_failed"]
                + self._terminal_outcomes["cancelled"]
                + self._terminal_outcomes["internal_failed"]
            )
            return {
                "scope": "process_local",
                "started_at_utc": self._started_at_utc,
                "last_updated_utc": self._last_updated_utc,
                "requests": {
                    "total": self._requests_received,
                    "received": self._requests_received,
                    "in_progress": self._requests_in_progress,
                    "completed": self._terminal_outcomes["completed"],
                    "failed": failed_total,
                    "terminal_outcomes": dict(self._terminal_outcomes),
                    "abstained": self._empty_context_abstained + self._model_abstained,
                    "empty_context_abstained": self._empty_context_abstained,
                    "model_abstained": self._model_abstained,
                    "withheld": self._requests_withheld,
                    "fallback_unverified": self._requests_fallback,
                },
                "retrieval": {
                    "strategy_counts": dict(self._strategy_counts),
                    "candidates_retrieved_total": self._candidates_retrieved_total,
                    "parents_context_total": self._parents_context_total,
                },
                "raes": {
                    "enforcement_counts": dict(self._enforcement_counts),
                    "registry_verification_counts": dict(self._registry_counts),
                    "assessor_degraded_counts": dict(self._assessor_degraded_counts),
                    "decisions": {
                        "admitted": self._admitted_total,
                        "selected": self._selected_total,
                        "not_selected": self._not_selected_total,
                        "rejected": self._rejected_total,
                        "escalated": self._escalated_total,
                    },
                    "conflicts_preserved_total": self._conflicts_preserved_total,
                    "graph_edges_total": self._graph_edges_total,
                },
                "guardrails": {
                    "pii_redacted_requests": self._pii_redacted_requests,
                    "ungrounded_requests": self._ungrounded_requests,
                    "withheld_requests": self._requests_withheld,
                },
                "latencies_ms": {
                    "total": _compute_latency_stats(list(self._total_ms)),
                    "retrieval": _compute_latency_stats(list(self._retrieval_ms)),
                    "rerank": _compute_latency_stats(list(self._rerank_ms)),
                    "context_and_raes": _compute_latency_stats(list(self._context_ms)),
                    "generation": _compute_latency_stats(list(self._generation_ms)),
                },
                "recent_events": list(self._recent_events),
            }


_OPERATIONAL_METRICS = OperationalMetricsStore()


def begin_operational_request() -> None:
    """Mark an in-scope request as received and in-progress in the process-local store."""
    _OPERATIONAL_METRICS.begin_request()


def record_operational_event(**kwargs: Any) -> None:
    """Record an observed operational request event into the process-local telemetry store."""
    _OPERATIONAL_METRICS.record_event(**kwargs)


def get_operational_metrics_snapshot() -> dict[str, Any]:
    """Return a thread-safe snapshot of observed operational metrics."""
    return _OPERATIONAL_METRICS.snapshot()


def reset_operational_metrics() -> None:
    """Reset the process-local operational telemetry store (primarily for deterministic tests)."""
    _OPERATIONAL_METRICS.reset()
