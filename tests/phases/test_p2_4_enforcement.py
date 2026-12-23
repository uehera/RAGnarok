"""
Deterministic tests for P2.4 retrieval fail-open removal,
gateway bundle enforcement, and EvidenceRegistry injection.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ragnarok.api.app import create_app
from ragnarok.cli.main import app as cli_app
from ragnarok.cli.repl import ReplSession
from ragnarok.context.contract import AssembledContextPayload, ContextBlock, ExpandedParentContext
from ragnarok.core.config import AppConfig, RaesConfig, RaesSecurityMode
from ragnarok.core.exceptions import (
    RaesFallbackBlockedError,
    RaesPolicyFailureError,
    RaesUnavailableError,
)
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.gateway import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    UniversalGenerationGateway,
    resolve_gateway_bundle_and_registry,
)
from ragnarok.generation.contract import GenerationResponse, LatencyMetrics
from ragnarok.retrieval.contract import ChildResultCandidate
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
from ragnarok.storage.database import DatabasePool


def _sample_parent_and_candidate() -> tuple[ExpandedParentContext, ChildResultCandidate]:
    doc_id = uuid4()
    parent_id = uuid4()
    content = "DuckDB stores analytical tables locally in embedded mode."
    parent = ExpandedParentContext(
        parent_chunk_id=parent_id,
        document_id=doc_id,
        filename="sample.md",
        heading_path=["Storage"],
        content=content,
        parent_index=0,
        best_child_rank=1,
    )
    cand = ChildResultCandidate(
        chunk_id=uuid4(),
        parent_chunk_id=parent_id,
        document_id=doc_id,
        content=content,
    )
    return parent, cand


def _sample_payload_with_bundle(
    *, with_bundle: bool = True, raes_verified: bool = True
) -> tuple[AssembledContextPayload, MagicMock]:
    doc_id = uuid4()
    parent_id = uuid4()
    content = "DuckDB stores analytical tables."
    block = ContextBlock(
        source_index=1,
        document_id=doc_id,
        filename="sample.md",
        parent_chunk_id=parent_id,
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
        provenance_map={"[Source 1]": {"filename": "sample.md", "parent_chunk_id": parent_id}},
    )
    if with_bundle:
        items = [
            GatewayEvidenceItem(
                evidence_id=parent_id,
                content_version=1,
                normalized_passage_hash=compute_normalized_passage_hash(content),
                admitted=True,
                selected=True,
                version_valid=True,
            )
        ]
        if raes_verified:
            payload.gateway_bundle = GatewayEvidenceBundle.create_raes_verified(
                query_id=uuid4(),
                context_payload=payload,
                items=items,
            )
        else:
            payload.gateway_bundle = GatewayEvidenceBundle(
                context_payload=payload,
                items=items,
                raes_verified=False,
            )
    mock_reg = MagicMock(spec=EvidenceRegistry)
    mock_reg.verify_version.return_value = True
    return payload, mock_reg


def _run_retrieval_with_raes_mock(cfg: AppConfig, raes_side_effect: Exception) -> tuple:
    parent, cand = _sample_parent_and_candidate()
    mock_ctx = MagicMock()
    mock_ctx.expander.expand.return_value = [parent]
    mock_ctx.context_guard = None
    fallback_payload = AssembledContextPayload(
        total_tokens=10,
        max_tokens_budget=4000,
        selected_parent_count=1,
        omitted_parent_count=0,
        assembled_context_text=f"[Source 1]: {parent.content}",
        context_blocks=[
            ContextBlock(
                source_index=1,
                document_id=parent.document_id,
                filename=parent.filename,
                parent_chunk_id=parent.parent_chunk_id,
                parent_index=0,
                heading_path=parent.heading_path,
                content=parent.content,
                token_count=10,
                best_child_rank=1,
            )
        ],
        provenance_map={},
    )
    mock_ctx.build_context.return_value = fallback_payload

    with (
        patch("ragnarok.retrieval.pipeline.get_db_pool", return_value=MagicMock()),
        patch("ragnarok.retrieval.pipeline.RelationalRepository", return_value=MagicMock()),
        patch("ragnarok.retrieval.pipeline.LexicalSearcher") as mock_lex_cls,
        patch("ragnarok.retrieval.pipeline.Path.exists", return_value=True),
        patch("ragnarok.retrieval.pipeline.Path.iterdir", return_value=[MagicMock(name="idx")]),
        patch("ragnarok.retrieval.pipeline.LexicalIndex.load", return_value=MagicMock()),
        patch("ragnarok.retrieval.pipeline.DenseIndex.load", side_effect=RuntimeError("skip")),
        patch(
            "ragnarok.retrieval.pipeline.ContextManagementService.from_config",
            return_value=mock_ctx,
        ),
        patch("ragnarok.evidence.EvidenceRegistry", return_value=MagicMock()),
        patch(
            "ragnarok.raes.raes_opt_config.get_shared_raes_opt_components",
            return_value={"spec": {"config_sha256": "0" * 64}},
        ),
        patch("ragnarok.raes.raes_opt_config.build_raes_opt_pipeline") as mock_raes_cls,
    ):
        mock_lex_cls.return_value.search.return_value = [cand]
        mock_raes = MagicMock()
        mock_raes.run.side_effect = raes_side_effect
        mock_raes_cls.return_value = mock_raes
        result = retrieve_and_assemble_context(
            query="What is DuckDB?",
            config=cfg,
            strategy="lexical",
            rerank=False,
        )
    return result, mock_ctx


def test_retrieval_blocks_fallback_when_disallowed_and_preserves_typed_errors() -> None:
    """When allow_fallback_on_error=False, RAES errors propagate and build_context is never called."""
    cfg = AppConfig(raes=RaesConfig(enabled=True, allow_fallback_on_error=False))

    with pytest.raises(RaesFallbackBlockedError) as exc_unexp:
        _run_retrieval_with_raes_mock(cfg, RuntimeError("unexpected boom"))
    assert isinstance(exc_unexp.value.__cause__, RuntimeError)

    with pytest.raises(RaesUnavailableError):
        _run_retrieval_with_raes_mock(cfg, RaesUnavailableError("registry down"))

    with pytest.raises(RaesPolicyFailureError):
        _run_retrieval_with_raes_mock(cfg, RaesPolicyFailureError("policy crash"))


def test_retrieval_explicit_fallback_in_normal_mode_marks_unverified() -> None:
    """Explicit allow_fallback_on_error=True in NORMAL marks telemetry unverified and bundle None."""
    cfg = AppConfig(
        raes=RaesConfig(
            enabled=True,
            security_mode=RaesSecurityMode.NORMAL,
            allow_fallback_on_error=True,
        )
    )
    (payload, _, _), mock_ctx = _run_retrieval_with_raes_mock(
        cfg, RaesUnavailableError("registry down")
    )
    assert mock_ctx.build_context.called
    assert payload.gateway_bundle is None
    assert payload.raes_telemetry is not None
    assert payload.raes_telemetry["fallback_used"] is True
    assert payload.raes_telemetry["raes_verified"] is False
    assert payload.raes_telemetry["enforcement_status"] == "FALLBACK_UNVERIFIED"


def test_retrieval_explicit_fallback_blocked_in_fail_closed_mode() -> None:
    """Even if allow_fallback_on_error=True, FAIL_CLOSED never falls back."""
    cfg = AppConfig(
        raes=RaesConfig(
            enabled=True,
            security_mode=RaesSecurityMode.FAIL_CLOSED,
            allow_fallback_on_error=True,
        )
    )
    with pytest.raises(RaesUnavailableError):
        _run_retrieval_with_raes_mock(cfg, RaesUnavailableError("registry down"))


def test_resolve_gateway_bundle_blocks_missing_bundle_when_raes_enabled() -> None:
    """Missing gateway_bundle with non-empty blocks raises RaesFallbackBlockedError."""
    payload, _ = _sample_payload_with_bundle(with_bundle=False)
    cfg = AppConfig(raes=RaesConfig(enabled=True, allow_fallback_on_error=False))
    with pytest.raises(RaesFallbackBlockedError):
        resolve_gateway_bundle_and_registry(payload, cfg)


def test_gateway_rejects_unverified_bundle_without_explicit_allowance() -> None:
    """Unverified bundle cannot enter grounded generation unless allow_unverified_context=True."""
    payload, _ = _sample_payload_with_bundle(with_bundle=True, raes_verified=False)
    gateway = UniversalGenerationGateway.from_config(config=AppConfig())
    with pytest.raises(GatewaySecurityViolation):
        gateway.verify_request(
            GenerationGatewayRequest(
                query="test",
                mode="grounded_rag",
                evidence_bundle=payload.gateway_bundle,
                allow_unverified_context=False,
            )
        )


def test_gateway_enforces_active_evidence_registry_version_check(tmp_path: Path) -> None:
    """Real DuckDB EvidenceRegistry blocks stale/missing evidence versions at the gateway."""
    db_path = tmp_path / "gateway_ver.duckdb"
    pool = DatabasePool(str(db_path))
    registry = EvidenceRegistry(pool)
    registry.ensure_schema()

    payload, _ = _sample_payload_with_bundle(with_bundle=True, raes_verified=True)
    gateway = UniversalGenerationGateway.from_config(config=AppConfig(), evidence_registry=registry)

    # Unregistered evidence_id -> version verification fails -> GatewaySecurityViolation
    with pytest.raises(GatewaySecurityViolation, match="EvidenceRegistry exact-version"):
        gateway.verify_request(
            GenerationGatewayRequest(
                query="test",
                mode="grounded_rag",
                evidence_bundle=payload.gateway_bundle,
            )
        )


def test_api_cli_and_repl_use_exact_raes_bundle_and_registry() -> None:
    """API /query, CLI query, and REPL all pass exact RAES bundle and active EvidenceRegistry."""
    payload, mock_reg = _sample_payload_with_bundle(with_bundle=True, raes_verified=True)
    expected_bundle = payload.gateway_bundle
    mock_resp = GenerationResponse(
        query="What is DuckDB?",
        answer="DuckDB stores analytical tables.",
        model_used="mock-model",
        citations=[],
        latency_metrics=LatencyMetrics(ttft_ms=10.0, total_duration_ms=20.0),
    )

    # 1. API /api/query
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
        assert mock_reg.verify_version.called

    # 2. CLI query
    mock_reg.verify_version.reset_mock()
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
        assert mock_reg.verify_version.called

    # 3. REPL execute_query
    mock_reg.verify_version.reset_mock()
    with (
        patch(
            "ragnarok.retrieval.pipeline.retrieve_and_assemble_context",
            return_value=(payload, [], {"retrieval_ms": 5.0}),
        ),
        patch("ragnarok.gateway.service.get_active_evidence_registry", return_value=mock_reg),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen,
    ):
        mock_gen.return_value.generate = AsyncMock(return_value=mock_resp)
        session = ReplSession()
        session.execute_query("What is DuckDB?")
        assert mock_reg.verify_version.called
        assert expected_bundle is payload.gateway_bundle
