"""Operational telemetry, metrics, and report download routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import Response

from ragnarok.core.telemetry import get_metric_catalog, get_operational_metrics_snapshot

router = APIRouter()


def _build_operational_metrics_payload() -> dict[str, Any]:
    """Build live operational runtime metrics without fabricated or benchmark numbers."""
    import ragnarok.api.routes as _routes
    from ragnarok.raes.raes_opt_config import check_raes_opt_readiness

    cfg = _routes.load_config()
    readiness = check_raes_opt_readiness()
    operational = get_operational_metrics_snapshot()
    health = _routes.inspect_corpus_and_index_health(
        db_path=_routes.resolve_repo_path(cfg.secrets.db_path),
        bm25_path=_routes.resolve_repo_path("data/indexes/bm25"),
        dense_path=_routes.resolve_repo_path("data/indexes/dense"),
        quarantine_path=_routes.resolve_repo_path(cfg.guardrails.quarantine_directory),
    )

    return {
        "schema_version": "raes-opt-metrics-v1",
        "system": {
            "app_name": cfg.general.app_name,
            "environment": cfg.general.environment,
            "architecture": "RAES-OPT" if cfg.raes.enabled else "RAGnarok (4-Way Guardrails)",
            "indexing_backend": cfg.indexing.backend,
            "config_sha256": readiness.get("config_sha256"),
            "raes_opt_ready": bool(readiness.get("raes_opt_ready")),
            "corpus_ready": bool(health["corpus_ready"]),
            "calibration_present": bool(readiness.get("calibration_present")),
            "models_ready": bool(readiness.get("models_ready")),
            "readiness_error": readiness.get("error"),
            "safeguards": {
                "raes_enabled": cfg.raes.enabled,
                "security_mode": cfg.raes.security_mode.value,
                "allow_fallback_on_error": cfg.raes.allow_fallback_on_error,
                "j10_enabled": cfg.raes.models.j10.enabled,
                "c09_enabled": cfg.raes.models.c09.enabled,
                "enable_grounding_check": cfg.guardrails.enable_grounding_check,
                "enable_injection_detection": cfg.guardrails.enable_injection_detection,
                "enable_pii_filter": cfg.guardrails.enable_pii_filter,
                "enable_multi_hop": cfg.hybrid_retrieval.enable_multi_hop,
                "context_max_tokens": cfg.context_management.max_tokens,
                "generation_model": cfg.generation.model,
            },
        },
        "corpus": {
            "db_status": health["db_status"],
            "db_error": health["db_error"],
            "db_size_bytes": health["db_size_bytes"],
            "document_count": health["document_count"],
            "parent_chunk_count": health["parent_chunk_count"],
            "child_chunk_count": health["child_chunk_count"],
            "quarantine_count": health["quarantine_count"],
            "bm25_index_ready": health["bm25_index_ready"],
            "bm25_index_detail": health["bm25_index_detail"],
            "dense_index_ready": health["dense_index_ready"],
            "dense_index_detail": health["dense_index_detail"],
            "corpus_ready": health["corpus_ready"],
        },
        "operational": operational,
        "metric_catalog": get_metric_catalog(),
    }


def _build_operational_report_markdown(payload: dict[str, Any]) -> str:
    """Render a factual Markdown operational report from live runtime telemetry."""
    sys_info = payload["system"]
    sg = sys_info["safeguards"]
    corpus = payload["corpus"]
    op = payload["operational"]
    reqs = op["requests"]
    raes = op["raes"]
    dec = raes["decisions"]
    lat = op["latencies_ms"]

    def _fmt_lat(bucket: dict[str, Any]) -> str:
        if not bucket or bucket.get("count", 0) == 0:
            return "N/A (0 observed)"
        return (
            f"n={bucket['count']}, p50={bucket['p50_ms']} ms, "
            f"p95={bucket['p95_ms']} ms, mean={bucket['mean_ms']} ms"
        )

    lines = [
        "# RAGnarok Operational Telemetry Report",
        "",
        "## 1. System & Guardrail Readiness",
        f"- Architecture: `{sys_info['architecture']}`",
        f"- Config SHA-256: `{sys_info['config_sha256']}`",
        f"- RAES-OPT Ready: `{sys_info['raes_opt_ready']}` (calibration={sys_info['calibration_present']}, models={sys_info['models_ready']})",
        f"- Security Mode: `{sg['security_mode']}` (`raes_enabled={sg['raes_enabled']}`, `allow_fallback_on_error={sg['allow_fallback_on_error']}`)",
        f"- Neural Gates: `j10_enabled={sg['j10_enabled']}`, `c09_enabled={sg['c09_enabled']}`",
        f"- Context Budget: `{sg['context_max_tokens']}` tokens",
        "",
        "## 2. Corpus & Storage",
        f"- DB Status: `{corpus['db_status']}`",
        f"- Documents: `{corpus['document_count'] if corpus['document_count'] is not None else 'N/A'}`",
        f"- Parent Chunks: `{corpus['parent_chunk_count'] if corpus['parent_chunk_count'] is not None else 'N/A'}`",
        f"- Child Chunks: `{corpus['child_chunk_count'] if corpus['child_chunk_count'] is not None else 'N/A'}`",
        f"- Quarantined Files: `{corpus['quarantine_count']}`",
        f"- Indexes Ready: `Lexical={corpus['bm25_index_ready']}`, `Dense={corpus['dense_index_ready']}`",
        "",
        "## 3. Request & Security Telemetry (Current Process)",
        f"- Process Started (UTC): `{op['started_at_utc']}`",
        f"- Last Updated (UTC): `{op['last_updated_utc'] or 'N/A'}`",
        f"- Requests: total=`{reqs['total']}`, completed=`{reqs['completed']}`, failed=`{reqs['failed']}`, abstained=`{reqs['abstained']}`, withheld=`{reqs['withheld']}`",
        f"- Evidence Decisions: admitted=`{dec['admitted']}`, selected=`{dec['selected']}`, not_selected=`{dec['not_selected']}`, rejected=`{dec['rejected']}`, escalated=`{dec['escalated']}`",
        f"- Conflicts Preserved: `{raes['conflicts_preserved_total']}`, Graph Edges: `{raes['graph_edges_total']}`",
        "",
        "## 4. Stage Latency Profiles",
        f"- Total End-to-End: {_fmt_lat(lat['total'])}",
        f"- Retrieval: {_fmt_lat(lat['retrieval'])}",
        f"- Reranking: {_fmt_lat(lat['rerank'])}",
        f"- Context Assembly: {_fmt_lat(lat['context_and_raes'])}",
        f"- Generation: {_fmt_lat(lat['generation'])}",
        "",
    ]
    return "\n".join(lines)


@router.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Returns canonical live operational telemetry, readiness, and corpus metrics."""
    return _build_operational_metrics_payload()


@router.get("/metrics/report")
def download_metrics_report() -> Response:
    """Downloads a factual Markdown report of live operational telemetry."""
    payload = _build_operational_metrics_payload()
    return Response(
        content=_build_operational_report_markdown(payload),
        media_type="text/markdown",
        headers={
            "Content-Disposition": 'attachment; filename="RAGnarok_Operational_Telemetry_Report.md"'
        },
    )


@router.get("/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    """Deprecated compatibility alias for /api/metrics (zero fabricated benchmark data)."""
    payload = _build_operational_metrics_payload()
    payload["deprecated"] = True
    payload["canonical_endpoint"] = "/api/metrics"
    return payload


@router.get("/benchmarks/report")
def download_benchmark_report() -> Response:
    """Deprecated compatibility alias for /api/metrics/report."""
    return download_metrics_report()
