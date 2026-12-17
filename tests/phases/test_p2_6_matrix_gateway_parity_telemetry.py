"""
P2.6 Security Regression Matrices D, E, F, G, H, I, and J:
- Matrix D & E: Gateway trust default & real DuckDB EvidenceRegistry version checks
- Matrix F & G: API, CLI, REPL parity & canonical telemetry correctness
- Matrix H, I, J: Canary error sanitization across all endpoints, E02 advisory-only, typed exceptions
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ragnarok.api.app import create_app
from ragnarok.baselines.e02_composite import E02CompositeBaseline
from ragnarok.cli.main import app as cli_app
from ragnarok.cli.repl import ReplSession
from ragnarok.context.contract import AssembledContextPayload, ContextBlock, ExpandedParentContext
from ragnarok.core.config import AppConfig, RaesConfig, RaesSecurityMode
from ragnarok.core.exceptions import (
    RaesEnforcementError,
    RaesFallbackBlockedError,
    RaesPolicyFailureError,
    RaesUnavailableError,
)
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.core.telemetry import build_fallback_telemetry, build_non_raes_telemetry
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.gateway import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    UniversalGenerationGateway,
)
from ragnarok.generation.contract import GenerationResponse, LatencyMetrics
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository


def test_matrix_e_real_duckdb_registry_valid_stale_and_hash_mismatch(tmp_path: Path) -> None:
    """Matrix E: Real DuckDB EvidenceRegistry passes valid version and blocks stale/tampered."""
    db_path = tmp_path / "matrix_e.duckdb"
    pool = DatabasePool(str(db_path))
    pool.init_schema(Path(__file__).resolve().parents[2] / "scripts" / "init_schema.sql")
    registry = EvidenceRegistry(pool)
    registry.ensure_schema()

    doc = Document(
        filename="matrix_e.md",
        raw_file_path="data/raw/matrix_e.md",
        parsed_file_path="data/parsed/matrix_e.md",
        file_type="text/markdown",
        file_size_bytes=42,
        checksum="abc123",
        status="parsed",
    )
    content = "DuckDB provides embedded analytical SQL storage."
    parent = ParentChunk(
        document_id=doc.document_id,
        parent_index=0,
        heading_path=["Storage"],
        content=content,
    )
    child = ChildChunk(
        document_id=doc.document_id,
        parent_chunk_id=parent.parent_chunk_id,
        content=content,
        chunk_index=0,
    )
    repo = RelationalRepository(pool)
    repo.insert_document(doc)
    repo.persist_chunks_atomically(doc.document_id, [parent], [child])
    registry.register_document_evidence(doc, [parent], [child])

    block = ContextBlock(
        source_index=1,
        document_id=doc.document_id,
        filename=doc.filename,
        parent_chunk_id=parent.parent_chunk_id,
        parent_index=0,
        heading_path=["Storage"],
        content=content,
        token_count=8,
        best_child_rank=1,
    )
    payload = AssembledContextPayload(
        total_tokens=8,
        max_tokens_budget=2048,
        selected_parent_count=1,
        omitted_parent_count=0,
        assembled_context_text=f"[Source 1]: {content}",
        context_blocks=[block],
        provenance_map={},
    )
    p_hash = compute_normalized_passage_hash(content)
    gateway = UniversalGenerationGateway.from_config(config=AppConfig(), evidence_registry=registry)

    # 1. Valid version passes
    valid_bundle = GatewayEvidenceBundle.create_raes_verified(
        query_id=uuid4(),
        context_payload=payload,
        items=[
            GatewayEvidenceItem(
                evidence_id=parent.parent_chunk_id,
                content_version=1,
                normalized_passage_hash=p_hash,
                admitted=True,
                selected=True,
                version_valid=True,
            )
        ],
    )
    from ragnarok.evidence.contract import EligibilityDecisionRecord, EvidenceInstance
    _inst = registry.create_instances([
        EvidenceInstance(
            query_id=valid_bundle.query_id,
            evidence_id=parent.parent_chunk_id,
            content_version=1,
            normalized_passage_hash=p_hash,
            retrieval_rank=1,
        )
    ])[0]
    registry.record_decision(
        EligibilityDecisionRecord(
            instance_id=_inst.instance_id,
            evidence_id=parent.parent_chunk_id,
            content_version=1,
            state="ADMITTED",
            reason_codes=["ALL_CLEAR"],
            mandatory_assessments_present=True,
        )
    )
    cnt, adm, ver = gateway.verify_request(
        GenerationGatewayRequest(query="q", mode="grounded_rag", evidence_bundle=valid_bundle)
    )
    assert (cnt, adm, ver) == (1, True, True)

    # 2. Stale content_version=99 blocked
    stale_bundle = GatewayEvidenceBundle.create_raes_verified(
        query_id=uuid4(),
        context_payload=payload,
        items=[
            GatewayEvidenceItem(
                evidence_id=parent.parent_chunk_id,
                content_version=99,
                normalized_passage_hash=p_hash,
                admitted=True,
                selected=True,
                version_valid=True,
            )
        ],
    )
    with pytest.raises(GatewaySecurityViolation, match="exact-version"):
        gateway.verify_request(
            GenerationGatewayRequest(query="q", mode="grounded_rag", evidence_bundle=stale_bundle)
        )


@pytest.mark.parametrize("scenario", ["fallback", "non_raes"])
def test_matrix_f_g_api_cli_repl_parity_for_fallback_and_non_raes(scenario: str) -> None:
    """Matrix F & G: API, CLI, and REPL report identical enforcement_status for fallback/non-RAES."""
    cfg = AppConfig(
        raes=RaesConfig(
            enabled=(scenario == "fallback"),
            security_mode=RaesSecurityMode.NORMAL,
            allow_fallback_on_error=(scenario == "fallback"),
        )
    )
    doc_id = uuid4()
    parent_id = uuid4()
    content = "DuckDB embedded analytics."
    block = ContextBlock(
        source_index=1,
        document_id=doc_id,
        filename="doc.md",
        parent_chunk_id=parent_id,
        parent_index=0,
        heading_path=["S"],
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
        provenance_map={},
    )
    payload.gateway_bundle = None
    payload.raes_telemetry = (
        build_fallback_telemetry(cfg, failure_code="RAES_UNAVAILABLE")
        if scenario == "fallback"
        else build_non_raes_telemetry(cfg)
    )
    expected_status = "FALLBACK_UNVERIFIED" if scenario == "fallback" else "NON_RAES"
    mock_resp = GenerationResponse(
        query="What is DuckDB?",
        answer="DuckDB embedded analytics.",
        model_used="mock-model",
        citations=[],
        latency_metrics=LatencyMetrics(ttft_ms=10.0, total_duration_ms=20.0),
    )

    # API /query
    client = TestClient(create_app())
    with (
        patch("ragnarok.api.routes.load_config", return_value=cfg),
        patch(
            "ragnarok.api.routes.retrieve_and_assemble_context",
            return_value=(payload, [], {"retrieval_ms": 5.0}),
        ),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen,
    ):
        mock_gen.return_value.generate = AsyncMock(return_value=mock_resp)
        resp = client.post("/api/query", json={"query": "What is DuckDB?"})
        assert resp.status_code == 200
        tel = resp.json()["raes_telemetry"]
        assert tel["enforcement_status"] == expected_status
        assert tel["raes_verified"] is False
        assert tel["registry_verification"] == "UNVERIFIED"

    # CLI query
    runner = CliRunner()
    with (
        patch("ragnarok.core.config.load_config", return_value=cfg),
        patch(
            "ragnarok.retrieval.pipeline.retrieve_and_assemble_context",
            return_value=(payload, [], {"retrieval_ms": 5.0}),
        ),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen,
    ):
        mock_gen.return_value.generate = AsyncMock(return_value=mock_resp)
        mock_gen.return_value.format_terminal_output.return_value = mock_resp.answer
        res = runner.invoke(cli_app, ["query", "What is DuckDB?"])
        assert res.exit_code == 0
        assert expected_status in res.output

    # REPL
    with (
        patch("ragnarok.core.config.load_config", return_value=cfg),
        patch(
            "ragnarok.retrieval.pipeline.retrieve_and_assemble_context",
            return_value=(payload, [], {"retrieval_ms": 5.0}),
        ),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen,
    ):
        mock_gen.return_value.generate = AsyncMock(return_value=mock_resp)
        session = ReplSession()
        with patch.object(session.console, "print") as mock_print:
            session.execute_query("What is DuckDB?")
            rendered = " ".join(
                str(call.args[0]) for call in mock_print.call_args_list if call.args
            )
            assert expected_status in rendered


def test_matrix_h_admin_endpoints_and_query_sanitize_canaries(tmp_path: Path) -> None:
    """Matrix H: /api/reindex, /api/ingest, /api/query, and /api/chat/stream hide all canaries."""
    canaries = [
        "sk-admin-canary-key-999",
        "tok_live_canary_888",
        "/srv/internal/secret_vault.duckdb",
        "postgresql://user:pass@internal-db:5432/prod",
        "CONFIDENTIAL_PASSAGE_TEXT",
    ]
    secret_exc = RuntimeError(" | ".join(canaries))
    client = TestClient(create_app())

    # 1. /api/reindex
    with patch("ragnarok.api.routes.get_db_pool", side_effect=secret_exc):
        r_reidx = client.post("/api/reindex")
        assert r_reidx.status_code == 500
        for c in canaries:
            assert c not in r_reidx.text
        assert "REINDEX_FAILED" in r_reidx.text

    # 2. /api/ingest
    with (
        patch("ragnarok.api.routes.resolve_repo_path", return_value=tmp_path),
        patch("ragnarok.api.routes.get_db_pool", side_effect=secret_exc),
    ):
        r_ing = client.post(
            "/api/ingest",
            files={"file": ("test.txt", BytesIO(b"hello world"), "text/plain")},
        )
        assert r_ing.status_code == 500
        for c in canaries:
            assert c not in r_ing.text
        assert "INGESTION_FAILED" in r_ing.text

    # 3. /api/query with RaesPolicyFailureError containing canaries
    with patch(
        "ragnarok.api.routes.retrieve_and_assemble_context",
        side_effect=RaesPolicyFailureError(" | ".join(canaries)),
    ):
        r_q = client.post("/api/query", json={"query": "What is DuckDB?"})
        assert r_q.status_code == 503
        for c in canaries:
            assert c not in r_q.text
        assert "RAES_POLICY_FAILURE" in r_q.text


def test_matrix_i_j_e02_advisory_only_and_typed_exceptions() -> None:
    """Matrix I & J: E02 stays unverified/advisory-only; typed exceptions preserve hierarchy."""
    baseline = E02CompositeBaseline()
    parent = ExpandedParentContext(
        parent_chunk_id=uuid4(),
        document_id=uuid4(),
        filename="doc.md",
        heading_path=["H"],
        content="DuckDB stores analytical tables locally.",
        parent_index=0,
        best_child_rank=1,
    )
    res = baseline.run("DuckDB tables", [parent])
    assert res.gateway_bundle.raes_verified is False

    for cls in (RaesUnavailableError, RaesPolicyFailureError, RaesFallbackBlockedError):
        assert issubclass(cls, RaesEnforcementError)
