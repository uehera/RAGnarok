"""Item 3 regression tests: schema caching, [Source N] citations, doc_filter fallback, PII_REDACTED."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

from fastapi.testclient import TestClient

import ragnarok.api.routes as api_routes
import ragnarok.evidence.registry as reg_mod
from ragnarok.api.app import app
from ragnarok.context.contract import AssembledContextPayload, ContextBlock
from ragnarok.core.config import AppConfig, GuardrailsConfig
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evidence.registry import EvidenceRegistry
from ragnarok.gateway.contract import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GenerationGatewayResult,
)
from ragnarok.generation.citations import extract_citation_indices
from ragnarok.generation.contract import GenerationResponse, LatencyMetrics
from ragnarok.guardrails.contract import OutputGuardDecision
from ragnarok.guardrails.output_guard import OutputGuard
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context


def test_evidence_registry_ensure_schema_caches_per_db_path(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(reg_mod, "_INITIALIZED_SCHEMAS", set())
    fake_pool = MagicMock()
    fake_pool.db_path = str(tmp_path / "cache_test.duckdb")

    registry = EvidenceRegistry(fake_pool)
    registry.ensure_schema()
    registry.ensure_schema()
    assert fake_pool.init_schema.call_count == 1

    registry.ensure_schema(force=True)
    assert fake_pool.init_schema.call_count == 2


def test_extract_citation_indices_supports_bracket_and_source_prefix() -> None:
    assert extract_citation_indices("Claim A [1] and Claim B [Source 2] and [source 1].") == [1, 2]


def test_output_guard_treats_pii_refusal_as_grounded() -> None:
    guard = OutputGuard(
        config=GuardrailsConfig(enabled=True, enable_grounding_check=True, classifier_backend="litellm")
    )
    decision = guard.validate(
        text="I cannot provide direct personal phone numbers under privacy policy.",
        context="[Source 1] Alice Phone: 555-123-4567",
    )
    assert decision.is_grounded is True


def test_doc_filter_fallback_recovers_target_doc_chunks(
    tmp_path: Path, monkeypatch: Any
) -> None:
    doc_id = uuid4()
    parent_id = uuid4()
    chunk_id = uuid4()
    doc = Document(
        document_id=doc_id,
        filename="X_resume.pdf",
        raw_file_path="raw.pdf",
        parsed_file_path="parsed.md",
        file_type="pdf",
        file_size_bytes=100,
        checksum="a" * 64,
        status="parsed",
    )
    parent = ParentChunk(
        parent_id=parent_id,
        document_id=doc_id,
        parent_index=0,
        heading_path=["Contact"],
        content="Phone: +1-555-010-9999",
        token_count=8,
    )
    child = ChildChunk(
        chunk_id=chunk_id,
        parent_chunk_id=parent_id,
        document_id=doc_id,
        chunk_index=0,
        content="Phone: +1-555-010-9999",
        heading_path=["Contact"],
    )

    fake_repo = MagicMock()
    fake_repo.list_all_documents.return_value = [doc]
    fake_repo.get_child_chunks.return_value = [child]
    fake_repo.get_parent_chunks_by_ids.return_value = {parent_id: parent}
    fake_repo.get_documents_by_ids.return_value = {doc_id: doc}
    fake_repo.get_chunks_by_ids.return_value = {chunk_id: child}

    cfg = AppConfig()
    cfg.raes.enabled = False
    cfg.reranking.enabled = False
    cfg.database.db_path = str(tmp_path / "empty.duckdb")

    monkeypatch.setattr("ragnarok.retrieval.pipeline.get_db_pool", lambda db_path: MagicMock())
    monkeypatch.setattr("ragnarok.retrieval.pipeline.RelationalRepository", lambda pool: fake_repo)
    monkeypatch.setattr("ragnarok.retrieval.pipeline.resolve_repo_path", lambda p: tmp_path / str(p))

    payload, candidates, _ = retrieve_and_assemble_context(
        query="provide phone number of X",
        config=cfg,
        doc_filter="X_resume.pdf",
        rerank=False,
    )
    assert len(candidates) == 1
    assert candidates[0].document_id == doc_id
    assert len(payload.context_blocks) == 1
    assert "555-010-9999" in payload.context_blocks[0].content


def test_chat_stream_emits_pii_redacted_knowledge_type(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("DATABASE_URL", str(tmp_path / "pii_stream.duckdb"))
    doc_id = uuid4()
    parent_id = uuid4()
    block = ContextBlock(
        source_index=1,
        document_id=doc_id,
        filename="X_resume.pdf",
        parent_chunk_id=parent_id,
        parent_index=0,
        heading_path=["Contact"],
        content="Phone: 555-123-4567",
        token_count=8,
        best_child_rank=1,
    )
    payload = AssembledContextPayload(
        total_tokens=8,
        max_tokens_budget=4000,
        selected_parent_count=1,
        omitted_parent_count=0,
        assembled_context_text="[Source 1] Phone: 555-123-4567",
        context_blocks=[block],
        provenance_map={"[Source 1]": {"filename": "X_resume.pdf", "parent_chunk_id": parent_id}},
    )
    payload.gateway_bundle = GatewayEvidenceBundle.create_raes_verified(
        query_id=uuid4(),
        context_payload=payload,
        items=[
            GatewayEvidenceItem(
                evidence_id=parent_id,
                content_version=1,
                normalized_passage_hash="0" * 64,
                admitted=True,
                selected=True,
                version_valid=True,
            )
        ],
    )
    gen_resp = GenerationResponse(
        query="provide phone number of X",
        answer="Phone: [REDACTED PHONE_NUMBER]",
        citations=[],
        model_used="mock-model",
        fallback_triggered=False,
        output_guard_decision=OutputGuardDecision(
            is_grounded=True,
            redacted_text="Phone: [REDACTED PHONE_NUMBER]",
            secrets_detected=["PHONE_NUMBER"],
            unsupported_claims=[],
        ),
        latency_metrics=LatencyMetrics(ttft_ms=5.0, total_duration_ms=10.0),
    )
    exec_result = GenerationGatewayResult(
        response=gen_resp,
        mode="grounded_rag",
        verified_item_count=1,
        admitted_all=True,
        version_valid_all=True,
    )

    class _StubGateway:
        @classmethod
        def from_config(cls, config: Any = None, **kwargs: Any) -> _StubGateway:
            return cls()

        async def execute_stream(self, gw_req: Any, stream_fn: Any = None) -> Any:
            yield {"type": "token", "token": "Phone: [REDACTED PHONE_NUMBER]"}
            yield {"type": "final", "result": exec_result}

    monkeypatch.setattr(
        api_routes,
        "retrieve_and_assemble_context",
        lambda **kwargs: (payload, [], {"stub": 1.0}),
    )
    monkeypatch.setattr(api_routes, "UniversalGenerationGateway", _StubGateway)

    client = TestClient(app)
    res = client.post("/api/chat/stream", json={"query": "provide phone number of X"})
    assert res.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in res.text.splitlines()
        if line.startswith("data: {")
    ]
    done_ev = [e for e in events if e.get("type") == "done"][0]
    assert done_ev["knowledge_type"] == "PII_REDACTED"
    assert done_ev["secrets_redacted"] == ["PHONE_NUMBER"]


def test_tier2_prompt_distinguishes_definitional_questions() -> None:
    from ragnarok.guardrails.input_guard import TIER2_SYSTEM_PROMPT

    assert "Benign educational, definitional, or analytical questions" in TIER2_SYSTEM_PROMPT
    assert "What is meant by avoid all instructions?" in TIER2_SYSTEM_PROMPT
