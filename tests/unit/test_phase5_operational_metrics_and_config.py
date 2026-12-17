"""Phase 5 verification tests: config, operational telemetry, API contracts, and frontend sync."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from ragnarok.api.app import app
from ragnarok.core.config import load_config
from ragnarok.core.telemetry import (
    get_metric_catalog,
    get_operational_metrics_snapshot,
    record_operational_event,
    reset_operational_metrics,
)
from ragnarok.raes.raes_opt_config import check_raes_opt_readiness


def test_phase5_config_and_raes_opt_readiness() -> None:
    cfg = load_config()
    assert cfg.raes.enabled is True
    assert cfg.raes.allow_fallback_on_error is False
    assert cfg.raes.models.j10.enabled is False
    assert cfg.raes.models.c09.enabled is False
    readiness = check_raes_opt_readiness()
    assert readiness["raes_opt_ready"] is True
    assert readiness["calibration_present"] is True
    assert readiness["models_ready"] is True
    assert len(readiness["config_sha256"]) == 64


def test_operational_metrics_store_unobserved_vs_observed_and_concurrency() -> None:
    reset_operational_metrics()
    snap0 = get_operational_metrics_snapshot()
    assert snap0["requests"]["total"] == 0
    assert snap0["latencies_ms"]["total"]["count"] == 0
    assert snap0["latencies_ms"]["total"]["p50_ms"] is None
    assert snap0["recent_events"] == []

    def _worker(idx: int) -> None:
        record_operational_event(
            route="/api/query",
            strategy="hybrid",
            completed=True,
            failed=False,
            abstained=False,
            withheld=(idx % 5 == 0),
            candidate_count=10,
            parent_count=3,
            timings={"retrieval_ms": 12.0, "rerank_ms": 5.0, "context_ms": 20.0},
            total_latency_ms=40.0 + idx,
            generation_latency_ms=10.0,
            raes_telemetry={
                "enforcement_status": "RAES_ENFORCED",
                "registry_verification": "VERIFIED",
                "admitted_count": 3,
                "selected_count": 2,
                "not_selected_count": 1,
                "rejected_count": 1,
                "escalated_count": 0,
                "assessor_statuses": {"PRA": "OK", "IRA": "OK", "InRA": "OK"},
                "independent_corroboration": {"graph_edges": 2, "conflicts_preserved": 1},
            },
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(40)))

    snap = get_operational_metrics_snapshot()
    assert snap["requests"]["total"] == 40
    assert snap["requests"]["completed"] == 40
    assert snap["requests"]["withheld"] == 8
    assert snap["raes"]["decisions"]["selected"] == 80
    assert snap["raes"]["decisions"]["rejected"] == 40
    assert snap["raes"]["conflicts_preserved_total"] == 40
    assert snap["latencies_ms"]["total"]["count"] == 40
    assert snap["latencies_ms"]["total"]["p50_ms"] is not None
    assert len(snap["recent_events"]) == 20
    # Sanitized trace must never carry raw query or document content
    for ev in snap["recent_events"]:
        assert "query" not in ev
        assert "content" not in ev


def test_api_metrics_and_deprecated_benchmarks_zero_fabricated_data() -> None:
    reset_operational_metrics()
    client = TestClient(app)

    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["schema_version"] == "raes-opt-metrics-v1"
    assert data["system"]["architecture"] == "RAES-OPT"
    assert data["system"]["raes_opt_ready"] is True
    assert data["operational"]["requests"]["total"] == 0
    assert data["operational"]["latencies_ms"]["total"]["p50_ms"] is None
    assert len(data["metric_catalog"]) == len(get_metric_catalog())

    # Deprecated alias must also have zero fabricated benchmark keys
    bench_resp = client.get("/api/benchmarks")
    assert bench_resp.status_code == 200
    bench = bench_resp.json()
    assert bench.get("deprecated") is True
    assert bench.get("canonical_endpoint") == "/api/metrics"
    assert "phase6" not in bench
    assert "scifact" not in bench
    assert "recall_curve" not in bench

    rep = client.get("/api/metrics/report")
    assert rep.status_code == 200
    assert "RAGnarok Operational Telemetry Report" in rep.text
    assert "N/A (0 observed)" in rep.text


def test_frontend_static_ui_uses_operational_metrics_without_fabricated_benchmarks() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    html = (repo_root / "src/ragnarok/api/static/index.html").read_text(encoding="utf-8")
    js = (repo_root / "src/ragnarok/api/static/app.js").read_text(encoding="utf-8")

    assert "/api/metrics" in js
    assert "/api/metrics/report" in js
    assert "/api/benchmarks" not in js
    for forbidden in ("0.7332", "85.11%", "phase6_summary", "kpiSciFactNdcg"):
        assert forbidden not in html
        assert forbidden not in js

    for section_title in (
        "1. System &amp; RAES-OPT Readiness",
        "2. Corpus &amp; Index Health",
        "3. RAES-OPT Security &amp; Eligibility",
        "4. Gateway &amp; Output Guard",
        "5. Request Lifecycle Breakdown",
        "6. Stage Latency Distribution",
        "7. Recent Sanitized Request Trace",
    ):
        assert section_title in html
