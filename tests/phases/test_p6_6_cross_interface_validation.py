"""
P6.6 — Cross-Interface (API, CLI, REPL, Static UI Asset) Validation Suite.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from ragnarok.api.app import create_app
from ragnarok.context.contract import AssembledContextPayload, ContextBlock
from ragnarok.core.config import AppConfig
from ragnarok.gateway import (
    GatewayEvidenceBundle,
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    UniversalGenerationGateway,
)
from ragnarok.generation.citations import resolve_citations


def _sample_context() -> AssembledContextPayload:
    blk = ContextBlock(
        source_index=1,
        document_id=uuid4(),
        filename="policy.md",
        parent_chunk_id=uuid4(),
        parent_index=0,
        heading_path=["Overview"],
        content="RAGnarok stores analytical evidence in DuckDB.",
        token_count=8,
        best_child_rank=1,
    )
    return AssembledContextPayload(
        total_tokens=8,
        max_tokens_budget=4000,
        selected_parent_count=1,
        omitted_parent_count=0,
        assembled_context_text="[Source 1] RAGnarok stores analytical evidence in DuckDB.",
        context_blocks=[blk],
        provenance_map={"[Source 1]": {"filename": "policy.md", "parent_chunk_id": str(blk.parent_chunk_id)}},
    )


def test_p6_6_static_browser_ui_assets_and_docs_served() -> None:
    """Verifies Browser UI HTML, JS, CSS, and /docs OpenAPI are served cleanly via FastAPI."""
    client = TestClient(create_app())
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "RAGnarok" in r_index.text
    for tab in ('data-tab="chat"', 'data-tab="library"', 'data-tab="vault"', 'data-tab="metrics"'):
        assert tab in r_index.text
    assert 'id="strategySelect"' in r_index.text
    assert 'id="rerankToggle"' in r_index.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert len(r_js.text) > 100

    r_css = client.get("/static/style.css")
    assert r_css.status_code == 200
    assert len(r_css.text) > 100

    r_docs = client.get("/docs")
    assert r_docs.status_code == 200


def test_p6_6_api_invalid_requests_and_citation_resolution() -> None:
    """Verifies API input validation (422 on missing/empty/blank query) and citation resolution."""
    client = TestClient(create_app())
    for bad_payload in ({}, {"query": ""}, {"query": "   "}):
        bad = client.post("/api/query", json=bad_payload)
        assert bad.status_code == 422

    payload = _sample_context()
    valid, ghost = resolve_citations("DuckDB is used [1], but [99] is invented.", payload.provenance_map)
    assert len(valid) == 1
    assert valid[0].citation_index == 1
    assert ghost == [99]


@pytest.mark.asyncio
async def test_p6_6_gateway_provider_failure_stream_interruption_and_security_rejection(tmp_path) -> None:
    """Verifies provider failure, streaming interruption, and tampered-bundle rejection at gateway."""
    from pathlib import Path

    from ragnarok.core.models import Document, ParentChunk
    from ragnarok.evidence.contract import EligibilityDecisionRecord, EvidenceInstance
    from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
    from ragnarok.storage.database import DatabasePool
    from ragnarok.storage.repository import RelationalRepository

    cfg = AppConfig()
    payload = _sample_context()
    qid = uuid4()
    pool = DatabasePool(db_path=tmp_path / "gw_p66.duckdb")
    pool.init_schema(Path(__file__).resolve().parents[2] / "scripts/init_schema.sql")
    repo = RelationalRepository(pool)
    registry = EvidenceRegistry(pool)
    registry.ensure_schema()
    for blk in payload.context_blocks:
        doc = Document(
            document_id=blk.document_id,
            filename=blk.filename,
            file_type="md",
            file_size_bytes=len(blk.content),
            checksum="a" * 64,
            raw_file_path=f"raw/{blk.filename}",
            parsed_file_path=f"parsed/{blk.filename}",
        )
        parent = ParentChunk(
            parent_chunk_id=blk.parent_chunk_id,
            document_id=blk.document_id,
            parent_index=blk.parent_index,
            content=blk.content,
            token_count=blk.token_count,
        )
        repo.insert_document(doc)
        repo.persist_chunks_atomically(doc.document_id, [parent], [])
        registry.register_document_evidence(doc, [parent], [], provenance_status="VERIFIED")
        inst = registry.create_instances(
            [
                EvidenceInstance(
                    query_id=qid,
                    evidence_id=blk.parent_chunk_id,
                    document_id=blk.document_id,
                    content_version=1,
                    normalized_passage_hash=compute_normalized_passage_hash(blk.content),
                )
            ]
        )[0]
        registry.record_decision(
            EligibilityDecisionRecord(
                instance_id=inst.instance_id,
                evidence_id=blk.parent_chunk_id,
                content_version=1,
                state="ADMITTED",
                reason_codes=["test_admitted"],
            )
        )

    class _FailingClient:
        def stream_completion(self, **kwargs: Any):
            raise RuntimeError("Upstream provider 503 unavailable")

    gw_fail = UniversalGenerationGateway.from_config(config=cfg, client=_FailingClient(), evidence_registry=registry)
    items = gw_fail.build_bundle_from_context(payload).items
    bundle = GatewayEvidenceBundle.create_raes_verified(query_id=qid, context_payload=payload, items=items)

    with pytest.raises(RuntimeError, match="All generation models in fallback chain failed"):
        await gw_fail.execute_async(
            GenerationGatewayRequest(query="What DB?", mode="grounded_rag", evidence_bundle=bundle)
        )

    class _InterruptingClient:
        def stream_completion(self, **kwargs: Any):
            async def _gen():
                yield "Partial answer [1]"
                raise ConnectionResetError("Stream interrupted mid-response")

            return _gen()

    gw_int = UniversalGenerationGateway.from_config(config=cfg, client=_InterruptingClient(), evidence_registry=registry)
    with pytest.raises(ConnectionResetError, match="Stream interrupted"):
        async for _ in gw_int.execute_stream(
            GenerationGatewayRequest(query="What DB?", mode="grounded_rag", evidence_bundle=bundle)
        ):
            pass

    # Tampered evidence bundle must raise GatewaySecurityViolation before generation
    tampered = bundle.model_copy(deep=True)
    tampered.context_payload.context_blocks[0].content = "Injected override"
    with pytest.raises(GatewaySecurityViolation, match="hash mismatch"):
        gw_fail.verify_request(
            GenerationGatewayRequest(query="What DB?", mode="grounded_rag", evidence_bundle=tampered)
        )


def test_p6_6_api_provider_failure_returns_safe_error_status() -> None:
    """Verifies /api/query returns structured HTTP 502 on upstream generation failure."""
    client = TestClient(create_app())
    payload = _sample_context()
    gw_tmp = UniversalGenerationGateway.from_config(config=AppConfig())
    items = gw_tmp.build_bundle_from_context(payload).items
    payload.gateway_bundle = GatewayEvidenceBundle.create_raes_verified(
        query_id=uuid4(), context_payload=payload, items=items
    )

    with (
        patch("ragnarok.api.routes.retrieve_and_assemble_context", return_value=(payload, [], {})),
        patch(
            "ragnarok.gateway.service.get_active_evidence_registry",
            return_value=MagicMock(verify_version=MagicMock(return_value=True)),
        ),
        patch("ragnarok.api.routes.UniversalGenerationGateway.execute", side_effect=RuntimeError("Groq 503")),
    ):
        resp = client.post("/api/query", json={"query": "What DB?"})
        assert resp.status_code == 502
        assert resp.json()["detail"] == "Upstream generation provider unavailable."
