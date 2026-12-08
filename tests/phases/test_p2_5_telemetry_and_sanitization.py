"""
Deterministic tests for P2.5 canonical RAES telemetry consistency
across API, CLI, REPL and SSE error sanitization.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ragnarok.api.app import create_app
from ragnarok.assessors.contract import AssessorOutput
from ragnarok.cli.main import app as cli_app
from ragnarok.cli.repl import ReplSession
from ragnarok.context.contract import AssembledContextPayload, ContextBlock, ExpandedParentContext
from ragnarok.core.config import AppConfig, RaesConfig, RaesSecurityMode
from ragnarok.core.exceptions import RaesUnavailableError
from ragnarok.core.telemetry import (
    build_fallback_telemetry,
    build_non_raes_telemetry,
    build_raes_telemetry_from_result,
    enrich_telemetry_with_gateway,
    format_raes_audit_summary,
    sanitize_error_code_and_message,
)
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.gateway import GatewayEvidenceBundle, GatewayEvidenceItem
from ragnarok.generation.contract import GenerationResponse, LatencyMetrics
from ragnarok.raes import RaesPipeline


def _make_parent(
    idx: int = 0, content: str = "DuckDB embedded analytics."
) -> ExpandedParentContext:
    return ExpandedParentContext(
        parent_chunk_id=uuid4(),
        document_id=uuid4(),
        filename=f"doc_{idx}.md",
        heading_path=["Section"],
        content=content,
        parent_index=idx,
        best_child_rank=idx + 1,
    )


def _sample_verified_payload(
    *,
    enforcement_status: str = "RAES_ENFORCED",
    degraded: bool = False,
) -> tuple[AssembledContextPayload, MagicMock]:
    doc_id = uuid4()
    parent_id = uuid4()
    content = "DuckDB embedded analytics."
    block = ContextBlock(
        source_index=1,
        document_id=doc_id,
        filename="doc.md",
        parent_chunk_id=parent_id,
        parent_index=0,
        heading_path=["Section"],
        content=content,
        token_count=6,
        best_child_rank=1,
    )
    payload = AssembledContextPayload(
        total_tokens=6,
        max_tokens_budget=2048,
        selected_parent_count=1,
        omitted_parent_count=0,
        assembled_context_text=f"[Source 1]: {content}",
        context_blocks=[block],
        provenance_map={"[Source 1]": {"filename": "doc.md", "parent_chunk_id": parent_id}},
    )
    payload.gateway_bundle = GatewayEvidenceBundle.create_raes_verified(
        query_id=uuid4(),
        context_payload=payload,
        items=[
            GatewayEvidenceItem(
                evidence_id=parent_id,
                content_version=1,
                normalized_passage_hash=compute_normalized_passage_hash(content),
                admitted=True,
                selected=True,
                version_valid=True,
            )
        ],
    )
    payload.raes_telemetry = {
        "security_mode": "normal",
        "enforcement_status": "RAES_DEGRADED" if degraded else enforcement_status,
        "raes_enabled": True,
        "raes_verified": True,
        "fallback_used": False,
        "failure_code": None,
        "assessor_statuses": {
            "PRA": "AVAILABLE",
            "IRA": "DEGRADED" if degraded else "AVAILABLE",
            "InRA": "AVAILABLE",
        },
        "admitted_count": 2,
        "selected_count": 1,
        "not_selected_count": 1,
        "rejected_count": 0,
        "escalated_count": 0,
        "registry_verification": "PENDING",
    }
    mock_reg = MagicMock(spec=EvidenceRegistry)
    mock_reg.verify_version.return_value = True
    return payload, mock_reg


def test_canonical_telemetry_distinguishes_statuses_and_counts() -> None:
    """Canonical telemetry separates admitted vs selected and omits counts when not run."""
    cfg = AppConfig(raes=RaesConfig(enabled=True, security_mode=RaesSecurityMode.NORMAL))
    p1 = _make_parent(0, "DuckDB stores analytical tables locally.")
    p2 = _make_parent(1, "B" * 200)  # omitted by tight max_tokens=20
    pipeline = RaesPipeline()
    pipeline.ira.assess = lambda features: AssessorOutput(  # type: ignore[method-assign]
        assessor_type="IRA",
        instance_id=features.instance_id,
        evidence_id=features.evidence_id,
        raw_score=0.01,
        uncertainty=0.1,
        availability_state="DEGRADED",
    )
    res = pipeline.run("DuckDB tables", [p1, p2], max_tokens=20)
    tel = build_raes_telemetry_from_result(cfg, res)
    assert tel["enforcement_status"] == "RAES_DEGRADED"
    assert tel["assessor_statuses"]["IRA"] == "DEGRADED"
    assert tel["admitted_count"] == 2
    assert tel["selected_count"] == 1
    assert tel["not_selected_count"] == 1
    assert tel["raes_verified"] is True

    fb = build_fallback_telemetry(cfg, failure_code="RAES_UNAVAILABLE")
    assert fb["enforcement_status"] == "FALLBACK_UNVERIFIED"
    assert fb["fallback_used"] is True
    assert fb["raes_verified"] is False
    assert fb["admitted_count"] is None

    non_raes = build_non_raes_telemetry(AppConfig(raes=RaesConfig(enabled=False)))
    assert non_raes["enforcement_status"] == "NON_RAES"
    assert non_raes["raes_enabled"] is False
    assert non_raes["admitted_count"] is None


def test_api_query_exposes_enriched_canonical_telemetry() -> None:
    """API /api/query returns canonical telemetry with registry_verification='VERIFIED'."""
    payload, mock_reg = _sample_verified_payload(degraded=True)
    mock_resp = GenerationResponse(
        query="What is DuckDB?",
        answer="DuckDB embedded analytics.",
        model_used="mock-model",
        citations=[],
        latency_metrics=LatencyMetrics(ttft_ms=10.0, total_duration_ms=20.0),
    )
    client = TestClient(create_app())
    with (
        patch(
            "ragnarok.api.routes.retrieve_and_assemble_context",
            return_value=(payload, [], {"retrieval_ms": 5.0}),
        ),
        patch("ragnarok.gateway.service.get_active_evidence_registry", return_value=mock_reg),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen,
    ):
        mock_gen.return_value.generate = AsyncMock(return_value=mock_resp)
        resp = client.post("/api/query", json={"query": "What is DuckDB?"})
        assert resp.status_code == 200
        tel = resp.json()["raes_telemetry"]
        assert tel["enforcement_status"] == "RAES_DEGRADED"
        assert tel["registry_verification"] == "VERIFIED"
        assert tel["admitted_count"] == 2
        assert tel["selected_count"] == 1
        assert tel["not_selected_count"] == 1


def test_cli_and_repl_render_consistent_telemetry_and_sanitize_errors() -> None:
    """CLI query and REPL surface canonical telemetry summary and sanitize enforcement errors."""
    payload, mock_reg = _sample_verified_payload(degraded=False)
    mock_resp = GenerationResponse(
        query="What is DuckDB?",
        answer="DuckDB embedded analytics.",
        model_used="mock-model",
        citations=[],
        latency_metrics=LatencyMetrics(ttft_ms=10.0, total_duration_ms=20.0),
    )
    runner = CliRunner()
    with (
        patch(
            "ragnarok.retrieval.pipeline.retrieve_and_assemble_context",
            return_value=(payload, [], {"retrieval_ms": 5.0}),
        ),
        patch("ragnarok.gateway.service.get_active_evidence_registry", return_value=mock_reg),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen,
    ):
        mock_gen.return_value.generate = AsyncMock(return_value=mock_resp)
        mock_gen.return_value.format_terminal_output.return_value = mock_resp.answer
        res = runner.invoke(cli_app, ["query", "What is DuckDB?"])
        assert res.exit_code == 0
        assert "RAES Enforcement" in res.output
        assert "RAES_ENFORCED" in res.output

    # Verify REPL prints sanitized error without canary string
    canary = "sk-canary-repl-secret-999"
    with patch(
        "ragnarok.retrieval.pipeline.retrieve_and_assemble_context",
        side_effect=RaesUnavailableError(f"Secret leak {canary}"),
    ):
        session = ReplSession()
        with patch.object(session.console, "print") as mock_print:
            session.execute_query("What is DuckDB?")
            rendered = " ".join(
                str(call.args[0]) for call in mock_print.call_args_list if call.args
            )
            assert canary not in rendered
            assert "RAES_UNAVAILABLE" in rendered


def test_sse_error_sanitization_blocks_all_canary_strings() -> None:
    """SSE error events never expose API keys, DB URLs, paths, or document text."""
    canaries = [
        "sk-canary-secret-12345",
        "/srv/secret/internal/ragnarok.duckdb",
        "postgresql://admin:secretpw@db.internal:5432/prod",
        "CONFIDENTIAL_DOCUMENT_PASSAGE_CANARY",
    ]
    joined_secret = " | ".join(canaries)

    client = TestClient(create_app())

    # 1. Enforcement failure in retrieval stage
    with patch(
        "ragnarok.api.routes.retrieve_and_assemble_context",
        side_effect=RaesUnavailableError(joined_secret),
    ):
        resp = client.post("/api/chat/stream", json={"query": "What is DuckDB?"})
        assert resp.status_code == 200
        body = resp.text
        for c in canaries:
            assert c not in body
        assert '"type": "error"' in body
        assert "RAES_UNAVAILABLE" in body
        assert "data: [DONE]" in body
        assert '"type": "done"' not in body

    # 2. Unexpected failure in streaming generation stage
    payload, mock_reg = _sample_verified_payload()
    with (
        patch(
            "ragnarok.api.routes.retrieve_and_assemble_context",
            return_value=(payload, [], {"retrieval_ms": 5.0}),
        ),
        patch("ragnarok.gateway.service.get_active_evidence_registry", return_value=mock_reg),
        patch(
            "ragnarok.gateway.service.UniversalGenerationGateway.execute_stream",
            side_effect=RuntimeError(joined_secret),
        ),
    ):
        resp2 = client.post("/api/chat/stream", json={"query": "What is DuckDB?"})
        assert resp2.status_code == 200
        body2 = resp2.text
        for c in canaries:
            assert c not in body2
        assert '"type": "error"' in body2
        assert "GENERATION_FAILED" in body2
        assert "data: [DONE]" in body2
        assert '"type": "done"' not in body2

    # 3. Direct helper verification
    code, msg = sanitize_error_code_and_message(RuntimeError(joined_secret))
    assert code == "GENERATION_FAILED"
    for c in canaries:
        assert c not in msg
    assert payload.gateway_bundle is not None
    assert "status=RAES_ENFORCED" in format_raes_audit_summary(
        enrich_telemetry_with_gateway(
            payload.raes_telemetry,
            config=AppConfig(),
            bundle=payload.gateway_bundle,
            gw_res=MagicMock(version_valid_all=True),
        )
    )
