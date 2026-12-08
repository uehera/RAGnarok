"""
Deterministic tests for P2.4.1 Gateway Trust Default Hardening.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from ragnarok.context.contract import AssembledContextPayload, ContextBlock, ExpandedParentContext
from ragnarok.core.config import AppConfig, RaesConfig, RaesSecurityMode
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.gateway import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    UniversalGenerationGateway,
)
from ragnarok.raes import RaesPipeline
from ragnarok.retrieval.contract import ChildResultCandidate
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
from ragnarok.storage.database import DatabasePool


def _empty_payload() -> AssembledContextPayload:
    return AssembledContextPayload(
        total_tokens=0,
        max_tokens_budget=2048,
        selected_parent_count=0,
        omitted_parent_count=0,
        assembled_context_text="",
        context_blocks=[],
        provenance_map={},
    )


def _payload_with_block() -> tuple[AssembledContextPayload, ContextBlock]:
    doc_id = uuid4()
    parent_id = uuid4()
    content = "DuckDB embedded storage."
    block = ContextBlock(
        source_index=1,
        document_id=doc_id,
        filename="doc.md",
        parent_chunk_id=parent_id,
        parent_index=0,
        heading_path=["Storage"],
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
    return payload, block


def test_gateway_evidence_bundle_defaults_to_unverified() -> None:
    """Omitting raes_verified or deserializing without it always yields raes_verified=False."""
    payload, block = _payload_with_block()
    item = GatewayEvidenceItem(
        evidence_id=block.parent_chunk_id,
        content_version=1,
        normalized_passage_hash=compute_normalized_passage_hash(block.content),
        admitted=True,
        selected=True,
        version_valid=True,
    )
    bundle = GatewayEvidenceBundle(context_payload=payload, items=[item])
    assert bundle.raes_verified is False

    deserialized = GatewayEvidenceBundle.model_validate(
        {"context_payload": payload.model_dump(), "items": [item.model_dump()]}
    )
    assert deserialized.raes_verified is False


def test_default_unverified_bundle_rejected_by_gateway() -> None:
    """Bundle with omitted or False raes_verified cannot pass gateway without explicit allowance."""
    payload, block = _payload_with_block()
    item = GatewayEvidenceItem(
        evidence_id=block.parent_chunk_id,
        content_version=1,
        normalized_passage_hash=compute_normalized_passage_hash(block.content),
        admitted=True,
        selected=True,
        version_valid=True,
    )
    omitted_bundle = GatewayEvidenceBundle(context_payload=payload, items=[item])
    gateway = UniversalGenerationGateway.from_config(config=AppConfig())

    with pytest.raises(GatewaySecurityViolation, match="Unverified evidence bundle"):
        gateway.verify_request(
            GenerationGatewayRequest(
                query="test",
                mode="grounded_rag",
                evidence_bundle=omitted_bundle,
            )
        )


def test_build_bundle_from_context_and_unverified_builder_stay_unverified() -> None:
    """Ordinary context helpers never produce raes_verified=True."""
    payload, _ = _payload_with_block()
    b1 = UniversalGenerationGateway.build_bundle_from_context(payload)
    b2 = UniversalGenerationGateway.build_unverified_bundle_from_context(payload)
    assert b1.raes_verified is False
    assert b2.raes_verified is False
    assert all(not item.admitted and not item.version_valid for item in b2.items)


def test_only_raes_pipeline_produces_verified_bundle() -> None:
    """Successful RaesPipeline.run() sets raes_verified=True via create_raes_verified."""
    parent = ExpandedParentContext(
        parent_chunk_id=uuid4(),
        document_id=uuid4(),
        filename="clean.md",
        heading_path=["Intro"],
        content="DuckDB stores analytical tables locally.",
        parent_index=0,
        best_child_rank=1,
    )
    res = RaesPipeline().run("DuckDB tables", [parent])
    assert res.gateway_bundle.raes_verified is True


def test_raes_disabled_retrieval_produces_no_verified_bundle() -> None:
    """raes.enabled=False never produces a RAES-verified bundle."""
    payload, _ = _payload_with_block()
    cfg = AppConfig(raes=RaesConfig(enabled=False))
    cand = ChildResultCandidate(
        chunk_id=uuid4(),
        parent_chunk_id=payload.context_blocks[0].parent_chunk_id,
        document_id=payload.context_blocks[0].document_id,
        content=payload.context_blocks[0].content,
    )
    mock_ctx = MagicMock()
    mock_ctx.build_context.return_value = payload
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
    ):
        mock_lex_cls.return_value.search.return_value = [cand]
        out_payload, _, _ = retrieve_and_assemble_context(
            "DuckDB", cfg, strategy="lexical", rerank=False
        )
    assert out_payload.gateway_bundle is None
    assert out_payload.raes_telemetry is not None
    assert out_payload.raes_telemetry["enforcement_status"] == "NON_RAES"
    assert out_payload.raes_telemetry["raes_verified"] is False


def test_verified_bundle_still_enforces_evidence_registry_and_unverified_never_admitted_all(
    tmp_path: Path,
) -> None:
    """Verified bundle enforces EvidenceRegistry; allowed unverified never sets admitted_all=True."""
    payload, block = _payload_with_block()
    db_path = tmp_path / "trust_default.duckdb"
    pool = DatabasePool(str(db_path))
    registry = EvidenceRegistry(pool)
    registry.ensure_schema()

    verified_bundle = GatewayEvidenceBundle.create_raes_verified(
        query_id=uuid4(),
        context_payload=payload,
        items=[
            GatewayEvidenceItem(
                evidence_id=block.parent_chunk_id,
                content_version=1,
                normalized_passage_hash=compute_normalized_passage_hash(block.content),
                admitted=True,
                selected=True,
                version_valid=True,
            )
        ],
    )
    gateway = UniversalGenerationGateway.from_config(
        config=AppConfig(raes=RaesConfig(security_mode=RaesSecurityMode.FAIL_CLOSED)),
        evidence_registry=registry,
    )
    with pytest.raises(GatewaySecurityViolation, match="EvidenceRegistry exact-version"):
        gateway.verify_request(
            GenerationGatewayRequest(
                query="test", mode="grounded_rag", evidence_bundle=verified_bundle
            )
        )

    unverified = UniversalGenerationGateway.build_unverified_bundle_from_context(payload)
    cnt, admitted_all, version_valid_all = gateway.verify_request(
        GenerationGatewayRequest(
            query="test",
            mode="grounded_rag",
            evidence_bundle=unverified,
            allow_unverified_context=True,
        )
    )
    assert cnt == 1
    assert admitted_all is False
    assert version_valid_all is False
