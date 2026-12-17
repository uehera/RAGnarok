"""
Tests for Milestone 3: DuckDB Evidence Registry, Versioning, Backfill, Rollback,
and Gateway Tamper Detection.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from ragnarok.context.contract import AssembledContextPayload, ContextBlock
from ragnarok.core.config import AppConfig, resolve_repo_path
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evidence import (
    EligibilityDecisionRecord,
    EvidenceAssessmentRecord,
    EvidenceInstance,
    EvidenceRegistry,
)
from ragnarok.gateway import (
    GatewaySecurityError,
    GenerationGatewayRequest,
    UniversalGenerationGateway,
)
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository


def test_evidence_registry_schema_migration_and_rollback(tmp_path: Path) -> None:
    """Verifies 002 migration and rollback preserve existing tables cleanly."""
    db_file = tmp_path / "test_reg.duckdb"
    with DatabasePool(db_path=str(db_file)) as pool:
        pool.init_schema(resolve_repo_path("scripts/init_schema.sql"))
        registry = EvidenceRegistry(pool)
        registry.ensure_schema()

        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_name IN (
                    'evidence_records', 'evidence_instances', 'evidence_assessments',
                    'eligibility_decisions', 'evidence_graph_edges', 'experiment_snapshots'
                );
                """
            )
            tables = {r[0] for r in cur.fetchall()}
            assert len(tables) == 6

        # Apply rollback
        pool.init_schema(resolve_repo_path("scripts/migrations/002_raes_evidence_registry_rollback.sql"))
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_name IN ('documents', 'parent_chunks', 'chunks', 'processing_jobs');
                """
            )
            legacy_tables = {r[0] for r in cur.fetchall()}
            assert len(legacy_tables) == 4


def test_evidence_registry_versioning_decisions_and_tamper_detection(tmp_path: Path) -> None:
    """Verifies append-only assessments/decisions, latest view, and DB tamper detection at Gateway."""
    db_file = tmp_path / "test_tamper.duckdb"
    with DatabasePool(db_path=str(db_file)) as pool:
        pool.init_schema(resolve_repo_path("scripts/init_schema.sql"))
        registry = EvidenceRegistry(pool)
        registry.ensure_schema()
        repo = RelationalRepository(pool)

        doc = Document(
            filename="policy.md",
            raw_file_path="data/raw/policy.md",
            parsed_file_path="data/parsed/policy.md",
            file_type="text/markdown",
            file_size_bytes=128,
            checksum="abc123sha256",
            status="parsed",
        )
        repo.insert_document(doc)

        parent = ParentChunk(
            document_id=doc.document_id,
            content="Verified security policy text.",
            parent_index=0,
            heading_path=["Policy"],
        )
        child = ChildChunk(
            document_id=doc.document_id,
            parent_chunk_id=parent.parent_chunk_id,
            content="Verified security policy text.",
            chunk_index=0,
            heading_path=["Policy"],
        )
        repo.persist_chunks_atomically(doc.document_id, [parent], [child])

        records = registry.register_document_evidence(doc, [parent], [child])
        assert len(records) == 2

        # Record instance, assessment, and append-only decisions
        query_id = uuid4()
        inst = EvidenceInstance(
            query_id=query_id,
            evidence_id=parent.parent_chunk_id,
            content_version=1,
            normalized_passage_hash=records[0].normalized_passage_hash,
            retrieval_rank=1,
            retrieval_scores={"rrf": 0.032},
        )
        registry.create_instances([inst])
        registry.record_assessment(
            EvidenceAssessmentRecord(
                instance_id=inst.instance_id,
                evidence_id=parent.parent_chunk_id,
                assessor_type="PRA",
                raw_score=0.2,
                calibrated_score=0.25,
                uncertainty=0.05,
                calibration_version="v1",
            )
        )
        registry.record_decision(
            EligibilityDecisionRecord(
                instance_id=inst.instance_id,
                evidence_id=parent.parent_chunk_id,
                content_version=1,
                state="ADMITTED",
                reason_codes=["ALL_CHECKS_PASSED"],
                mandatory_assessments_present=True,
            )
        )
        latest = registry.get_latest_decision(parent.parent_chunk_id, 1)
        assert latest is not None
        assert latest.state == "ADMITTED"

        # Gateway verifies valid version cleanly
        gateway = UniversalGenerationGateway.from_config(
            config=AppConfig(), evidence_registry=registry
        )
        block = ContextBlock(
            source_index=1,
            document_id=doc.document_id,
            filename=doc.filename,
            parent_chunk_id=parent.parent_chunk_id,
            parent_index=0,
            heading_path=["Policy"],
            content=parent.content,
            token_count=5,
            best_child_rank=1,
        )
        payload = AssembledContextPayload(
            total_tokens=5,
            max_tokens_budget=4000,
            selected_parent_count=1,
            omitted_parent_count=0,
            assembled_context_text=f"[Source 1] {parent.content}",
            context_blocks=[block],
            provenance_map={
                "[Source 1]": {
                    "filename": doc.filename,
                    "parent_chunk_id": str(parent.parent_chunk_id),
                }
            },
        )
        bundle = gateway.build_bundle_from_context(payload)
        bundle.raes_verified = True
        from ragnarok.evidence.registry import compute_normalized_passage_hash
        inst = registry.create_instances([
            EvidenceInstance(
                query_id=bundle.query_id,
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
        req = GenerationGatewayRequest(
            query="What is the policy?", mode="grounded_rag", evidence_bundle=bundle
        )
        verified_count, admitted_all, version_valid_all = gateway.verify_request(req)
        assert verified_count == 1
        assert admitted_all is True
        assert version_valid_all is True

        # Tamper with parent_chunks.content directly in DuckDB!
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE parent_chunks SET content = ? WHERE parent_chunk_id = ?;",
                ("Tampered malicious content!", parent.parent_chunk_id),
            )

        with pytest.raises(GatewaySecurityError, match="exact-version validation failed"):
            gateway.verify_request(req)


def test_backfill_v1_to_raes_idempotent(tmp_path: Path) -> None:
    """Verifies scripts/migrate_v1_to_raes.py backfills existing chunks idempotently."""
    from scripts.setup.migrate_v1_to_raes import backfill_evidence_registry

    db_file = tmp_path / "legacy.duckdb"
    with DatabasePool(db_path=str(db_file)) as pool:
        pool.init_schema(resolve_repo_path("scripts/init_schema.sql"))
        repo = RelationalRepository(pool)
        doc = Document(
            filename="legacy.md",
            raw_file_path="data/raw/legacy.md",
            parsed_file_path="data/parsed/legacy.md",
            file_type="text/markdown",
            file_size_bytes=50,
            checksum="legacy_sha",
            status="parsed",
        )
        repo.insert_document(doc)
        parent = ParentChunk(document_id=doc.document_id, content="Legacy parent.", parent_index=0)
        child = ChildChunk(
            document_id=doc.document_id,
            parent_chunk_id=parent.parent_chunk_id,
            content="Legacy child.",
            chunk_index=0,
        )
        repo.persist_chunks_atomically(doc.document_id, [parent], [child])

    count1 = backfill_evidence_registry(db_path=db_file, backup=False)
    assert count1 == 2
    # Idempotent second run should not fail
    count2 = backfill_evidence_registry(db_path=db_file, backup=False)
    assert count2 == 2
