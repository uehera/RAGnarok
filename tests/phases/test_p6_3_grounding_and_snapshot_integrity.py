"""
P6.3 — Grounding Guardrail and Evidence Snapshot Integrity Regression & Verification Suite.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from ragnarok.context.contract import AssembledContextPayload, ContextBlock
from ragnarok.core.config import AppConfig, GuardrailsConfig, resolve_repo_path
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evidence import EvidenceRegistry
from ragnarok.gateway import (
    GatewayEvidenceBundle,
    GatewaySecurityViolation,
    GenerationGatewayRequest,
    UniversalGenerationGateway,
)
from ragnarok.gateway.contract import compute_evidence_snapshot_hash
from ragnarok.generation.service import GenerationService
from ragnarok.guardrails.deberta_classifiers import NLIGroundingError
from ragnarok.guardrails.output_guard import UNGROUNDED_VIOLATION_MESSAGE, OutputGuard
from ragnarok.policy.eligibility import RaesSecurityMode
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository


def _make_two_block_payload() -> tuple[AssembledContextPayload, list[ContextBlock]]:
    b1 = ContextBlock(
        source_index=1,
        document_id=uuid4(),
        filename="doc1.md",
        parent_chunk_id=uuid4(),
        parent_index=0,
        heading_path=["Sec 1"],
        content="RAGnarok uses DuckDB for embedded analytical storage.",
        token_count=9,
        best_child_rank=1,
    )
    b2 = ContextBlock(
        source_index=2,
        document_id=uuid4(),
        filename="doc2.md",
        parent_chunk_id=uuid4(),
        parent_index=1,
        heading_path=["Sec 2"],
        content="RAES screens evidence before generation.",
        token_count=6,
        best_child_rank=2,
    )
    payload = AssembledContextPayload(
        total_tokens=15,
        max_tokens_budget=4000,
        selected_parent_count=2,
        omitted_parent_count=0,
        assembled_context_text="[Source 1] RAGnarok uses DuckDB...\n[Source 2] RAES screens evidence...",
        context_blocks=[b1, b2],
        provenance_map={
            "[Source 1]": {"filename": "doc1.md", "parent_chunk_id": str(b1.parent_chunk_id)},
            "[Source 2]": {"filename": "doc2.md", "parent_chunk_id": str(b2.parent_chunk_id)},
        },
    )
    return payload, [b1, b2]


def test_p6_3_default_grounding_policy_and_deberta_fail_closed_behavior() -> None:
    """Default config preserves enable_grounding_check=False; DeBERTa NLI failure respects fail_closed."""
    cfg = AppConfig()
    assert cfg.guardrails.enable_grounding_check is False
    assert cfg.guardrails.classifier_backend == "litellm"

    failing_nli = MagicMock()
    failing_nli.predict_grounding_score.side_effect = NLIGroundingError("Local NLI model unavailable")

    guard_closed = OutputGuard(
        config=GuardrailsConfig(
            enabled=True,
            classifier_backend="deberta",
            enable_grounding_check=True,
            fail_closed=True,
        ),
        nli_classifier=failing_nli,
    )
    dec_closed = guard_closed.validate("DuckDB is used.", context="RAGnarok uses DuckDB.")
    assert dec_closed.is_grounded is False
    assert dec_closed.redacted_text == UNGROUNDED_VIOLATION_MESSAGE
    assert any("fail-closed" in c for c in dec_closed.unsupported_claims)

    guard_open = OutputGuard(
        config=GuardrailsConfig(
            enabled=True,
            classifier_backend="deberta",
            enable_grounding_check=True,
            fail_closed=False,
        ),
        nli_classifier=failing_nli,
    )
    dec_open = guard_open.validate("DuckDB is used.", context="RAGnarok uses DuckDB.")
    assert dec_open.is_grounded is True


@pytest.mark.asyncio
async def test_p6_3_generation_service_respects_fail_closed_on_guard_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GenerationService.generate must not fail open when guardrails_config.fail_closed=True."""

    class _FakeStreamClient:
        def stream_completion(self, **kwargs: Any):
            async def _gen():
                yield "DuckDB is used [1]."

            return _gen()

    cfg = AppConfig()
    guard_cfg = GuardrailsConfig(enabled=True, enable_grounding_check=True, fail_closed=True)
    service = GenerationService.from_config(config=cfg, client=_FakeStreamClient())
    service.generator.guardrails_config = guard_cfg

    import ragnarok.guardrails.service as gs_mod

    monkeypatch.setattr(
        gs_mod.GuardrailsService,
        "validate_output",
        MagicMock(side_effect=RuntimeError("Grounding backend crash")),
    )

    payload, _ = _make_two_block_payload()
    resp = await service.generate(query="What does RAGnarok use?", context=payload, render_live=False)
    assert resp.answer == UNGROUNDED_VIOLATION_MESSAGE
    assert resp.output_guard_decision is not None
    assert resp.output_guard_decision.is_grounded is False


def test_p6_3_snapshot_determinism_and_tamper_detection(tmp_path: Path) -> None:
    """Aggregate snapshot hash is deterministic and detects missing, extra, reordered, version-changed, and tampered evidence."""
    cfg = AppConfig()
    mock_reg = MagicMock()
    mock_reg.verify_version.return_value = True
    gateway = UniversalGenerationGateway.from_config(config=cfg, evidence_registry=mock_reg)
    payload, blocks = _make_two_block_payload()

    bundle_a = gateway.build_bundle_from_context(payload)
    bundle_b = gateway.build_bundle_from_context(payload)
    assert bundle_a.version_snapshot_hash != ""
    assert bundle_a.version_snapshot_hash == bundle_b.version_snapshot_hash

    raes_bundle = GatewayEvidenceBundle.create_raes_verified(
        query_id=uuid4(),
        context_payload=payload,
        items=bundle_a.items,
    )
    assert raes_bundle.version_snapshot_hash == bundle_a.version_snapshot_hash

    verified_count, admitted_all, version_valid_all = gateway.verify_request(
        GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=raes_bundle)
    )
    assert verified_count == 2
    assert admitted_all is True
    assert version_valid_all is True

    # 1. Missing context block
    missing_bundle = raes_bundle.model_copy(deep=True)
    missing_bundle.context_payload.context_blocks.pop()
    with pytest.raises(GatewaySecurityViolation, match="Missing context block"):
        gateway.verify_request(
            GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=missing_bundle)
        )

    # 2. Extra / injected context block
    extra_bundle = raes_bundle.model_copy(deep=True)
    extra_block = blocks[0].model_copy(update={"parent_chunk_id": uuid4(), "source_index": 3})
    extra_bundle.context_payload.context_blocks.append(extra_block)
    with pytest.raises(GatewaySecurityViolation, match="Unexpected context block"):
        gateway.verify_request(
            GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=extra_bundle)
        )

    # 3. Reordered evidence items
    reordered_bundle = raes_bundle.model_copy(deep=True)
    reordered_bundle.items = list(reversed(reordered_bundle.items))
    with pytest.raises(GatewaySecurityViolation, match="version_snapshot_hash mismatch"):
        gateway.verify_request(
            GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=reordered_bundle)
        )

    # 4. Version-changed evidence item
    version_changed = raes_bundle.model_copy(deep=True)
    version_changed.items[0].content_version = 2
    with pytest.raises(GatewaySecurityViolation, match="version_snapshot_hash mismatch"):
        gateway.verify_request(
            GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=version_changed)
        )

    # 5. Stale / mismatched or empty snapshot hash
    stale_bundle = raes_bundle.model_copy(deep=True)
    stale_bundle.version_snapshot_hash = "0" * 64
    with pytest.raises(GatewaySecurityViolation, match="version_snapshot_hash mismatch"):
        gateway.verify_request(
            GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=stale_bundle)
        )

    empty_hash_bundle = raes_bundle.model_copy(deep=True)
    empty_hash_bundle.version_snapshot_hash = ""
    with pytest.raises(GatewaySecurityViolation, match="Missing version_snapshot_hash"):
        gateway.verify_request(
            GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=empty_hash_bundle)
        )

    # Canonical get_db_pool returns same pool for relative vs resolved path
    from ragnarok.storage.database import get_db_pool

    rel_path = tmp_path / "sub" / ".." / "canon_pool.duckdb"
    abs_path = (tmp_path / "canon_pool.duckdb").resolve()
    assert get_db_pool(str(rel_path)) is get_db_pool(str(abs_path))

    # 6. Per-item DuckDB EvidenceRegistry verification remains operational
    db_path = tmp_path / "p6_3_registry.duckdb"
    pool = DatabasePool(str(db_path))
    pool.init_schema(resolve_repo_path("scripts/init_schema.sql"))
    repo = RelationalRepository(pool)
    registry = EvidenceRegistry(pool)
    registry.ensure_schema()
    for blk in blocks:
        doc = Document(
            document_id=blk.document_id,
            filename=blk.filename,
            raw_file_path=f"/tmp/{blk.filename}",
            parsed_file_path=f"/tmp/parsed/{blk.filename}",
            file_type="text/markdown",
            file_size_bytes=len(blk.content),
            checksum=f"sha256_{blk.document_id}",
            status="parsed",
        )
        repo.insert_document(doc)
        parent = ParentChunk(
            parent_chunk_id=blk.parent_chunk_id,
            document_id=blk.document_id,
            content=blk.content,
            parent_index=blk.parent_index,
            heading_path=blk.heading_path,
        )
        child = ChildChunk(
            document_id=blk.document_id,
            parent_chunk_id=blk.parent_chunk_id,
            content=blk.content,
            chunk_index=0,
            heading_path=blk.heading_path,
        )
        repo.persist_chunks_atomically(doc.document_id, [parent], [child])
        registry.register_document_evidence(doc, [parent], [child])
        from ragnarok.evidence.contract import EligibilityDecisionRecord, EvidenceInstance
        from ragnarok.evidence.registry import compute_normalized_passage_hash
        inst = registry.create_instances([
            EvidenceInstance(
                query_id=raes_bundle.query_id,
                evidence_id=parent.parent_chunk_id,
                content_version=1,
                normalized_passage_hash=compute_normalized_passage_hash(parent.content),
                retrieval_rank=1,
            )
        ])[0]
        registry.record_decision(
            EligibilityDecisionRecord(
                instance_id=inst.instance_id,
                evidence_id=parent.parent_chunk_id,
                content_version=1,
                state="ADMITTED",
                reason_codes=["ALL_CLEAR"],
                mandatory_assessments_present=True,
            )
        )
    reg_gateway = UniversalGenerationGateway.from_config(config=cfg, evidence_registry=registry)
    assert reg_gateway.verify_request(
        GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=raes_bundle)
    ) == (2, True, True)

    v2_bundle = raes_bundle.model_copy(deep=True)
    v2_bundle.items[0].content_version = 2
    v2_bundle.version_snapshot_hash = compute_evidence_snapshot_hash(
        v2_bundle.items, v2_bundle.context_payload.context_blocks
    )
    with pytest.raises(GatewaySecurityViolation, match="EvidenceRegistry exact-version"):
        reg_gateway.verify_request(
            GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=v2_bundle)
        )


@pytest.mark.asyncio
async def test_p6_3_streaming_and_security_modes_enforce_grounding_and_snapshot() -> None:
    """Streaming path enforces both snapshot integrity and OutputGuard Layer 2 grounding across modes."""

    class _StubClient:
        def stream_completion(self, **kwargs: Any):
            async def _gen():
                yield "Contradictory claim [1]."

            return _gen()

    cfg = AppConfig()
    cfg.guardrails.enable_grounding_check = True
    cfg.guardrails.classifier_backend = "deberta"
    cfg.guardrails.fail_closed = True

    contradicting_nli = MagicMock()
    contradicting_nli.predict_grounding_score.return_value = {"contradiction": 0.92, "entailment": 0.05}

    mock_reg = MagicMock()
    mock_reg.verify_version.return_value = True
    gateway = UniversalGenerationGateway.from_config(config=cfg, client=_StubClient(), evidence_registry=mock_reg)
    gateway.output_guard = OutputGuard(config=cfg.guardrails, nli_classifier=contradicting_nli)

    payload, _ = _make_two_block_payload()
    items = gateway.build_bundle_from_context(payload).items
    bundle = GatewayEvidenceBundle.create_raes_verified(
        query_id=uuid4(), context_payload=payload, items=items
    )

    events = [
        ev
        async for ev in gateway.execute_stream(
            GenerationGatewayRequest(query="test", mode="grounded_rag", evidence_bundle=bundle)
        )
    ]
    final_ev = [e for e in events if e["type"] == "final"][0]
    assert final_ev["result"].response.answer == UNGROUNDED_VIOLATION_MESSAGE
    assert final_ev["result"].response.output_guard_decision.is_grounded is False
    assert [m.value for m in RaesSecurityMode] == ["normal", "restricted", "fail_closed"]
