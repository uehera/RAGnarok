"""
DuckDB Evidence Registry Service.

Manages canonical EvidenceRecords, query-specific EvidenceInstances,
append-only assessment/decision logs, and exact-version tamper validation.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from uuid import UUID

import structlog

from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evidence.contract import (
    EligibilityDecisionRecord,
    EvidenceAssessmentRecord,
    EvidenceInstance,
    EvidenceRecord,
    ProvenanceStatus,
)
from ragnarok.storage.database import DatabasePool

logger = structlog.get_logger(__name__)

_DEFAULT_MIGRATION_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "migrations"
    / "002_raes_evidence_registry.sql"
)


def compute_normalized_passage_hash(text: str) -> str:
    """Computes deterministic SHA-256 hash over NFKD/whitespace-normalized passage text."""
    normalized = " ".join(unicodedata.normalize("NFKD", text).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class EvidenceRegistry:
    """DuckDB-backed Evidence Registry for versioned evidence tracking and auditability."""

    def __init__(self, pool: DatabasePool) -> None:
        self.pool = pool

    def ensure_schema(self, migration_sql_path: Path | str | None = None) -> None:
        """Idempotently applies the RAES Evidence Registry DDL."""
        sql_path = (
            Path(migration_sql_path) if migration_sql_path is not None else _DEFAULT_MIGRATION_PATH
        )
        self.pool.init_schema(sql_path)

    def register_document_evidence(
        self,
        document: Document,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        provenance_status: ProvenanceStatus = "UNKNOWN",
        publisher_identity: str | None = None,
        origin_uri: str | None = None,
        content_version: int = 1,
    ) -> list[EvidenceRecord]:
        """Registers canonical EvidenceRecords for parent and child chunks in DuckDB."""
        records: list[EvidenceRecord] = []
        for parent in parent_chunks:
            records.append(
                EvidenceRecord(
                    evidence_id=parent.parent_chunk_id,
                    document_id=document.document_id,
                    parent_chunk_id=parent.parent_chunk_id,
                    chunk_id=None,
                    content_version=content_version,
                    source_file_hash=document.checksum,
                    normalized_passage_hash=compute_normalized_passage_hash(parent.content),
                    publisher_identity=publisher_identity,
                    origin_uri=origin_uri,
                    provenance_status=provenance_status,
                )
            )
        for child in child_chunks:
            records.append(
                EvidenceRecord(
                    evidence_id=child.chunk_id,
                    document_id=document.document_id,
                    parent_chunk_id=child.parent_chunk_id,
                    chunk_id=child.chunk_id,
                    content_version=content_version,
                    source_file_hash=document.checksum,
                    normalized_passage_hash=compute_normalized_passage_hash(child.content),
                    publisher_identity=publisher_identity,
                    origin_uri=origin_uri,
                    provenance_status=provenance_status,
                )
            )

        if not records:
            return []

        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            for rec in records:
                cur.execute(
                    """
                    INSERT INTO evidence_records (
                        evidence_id, document_id, parent_chunk_id, chunk_id,
                        content_version, source_file_hash, normalized_passage_hash,
                        publisher_identity, origin_uri, provenance_status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (evidence_id) DO NOTHING;
                    """,
                    (
                        rec.evidence_id,
                        rec.document_id,
                        rec.parent_chunk_id,
                        rec.chunk_id,
                        rec.content_version,
                        rec.source_file_hash,
                        rec.normalized_passage_hash,
                        rec.publisher_identity,
                        rec.origin_uri,
                        rec.provenance_status,
                    ),
                )
        return records

    def get_record(self, evidence_id: UUID) -> EvidenceRecord | None:
        """Fetches a canonical EvidenceRecord by its evidence_id."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT evidence_id, document_id, parent_chunk_id, chunk_id,
                       content_version, source_file_hash, normalized_passage_hash,
                       publisher_identity, origin_uri, provenance_status, created_at
                FROM evidence_records
                WHERE evidence_id = ?;
                """,
                (evidence_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return EvidenceRecord(
                evidence_id=row[0],
                document_id=row[1],
                parent_chunk_id=row[2],
                chunk_id=row[3],
                content_version=row[4],
                source_file_hash=row[5],
                normalized_passage_hash=row[6],
                publisher_identity=row[7],
                origin_uri=row[8],
                provenance_status=row[9],
                created_at=row[10],
            )

    def create_instances(self, instances: list[EvidenceInstance]) -> list[EvidenceInstance]:
        """Persists query-specific EvidenceInstances in DuckDB."""
        if not instances:
            return []
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            for inst in instances:
                cur.execute(
                    """
                    INSERT INTO evidence_instances (
                        instance_id, query_id, evidence_id, content_version,
                        normalized_passage_hash, retrieval_rank, retrieval_scores_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        inst.instance_id,
                        inst.query_id,
                        inst.evidence_id,
                        inst.content_version,
                        inst.normalized_passage_hash,
                        inst.retrieval_rank,
                        json.dumps(inst.retrieval_scores),
                    ),
                )
        return instances

    def record_assessment(self, assessment: EvidenceAssessmentRecord) -> EvidenceAssessmentRecord:
        """Appends a risk assessment record (append-only)."""
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO evidence_assessments (
                    assessment_id, instance_id, evidence_id, assessor_type,
                    raw_score, calibrated_score, uncertainty, calibration_version,
                    feature_refs, availability_state
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    assessment.assessment_id,
                    assessment.instance_id,
                    assessment.evidence_id,
                    assessment.assessor_type,
                    assessment.raw_score,
                    assessment.calibrated_score,
                    assessment.uncertainty,
                    assessment.calibration_version,
                    json.dumps(assessment.feature_refs),
                    assessment.availability_state,
                ),
            )
        return assessment

    def record_decision(self, decision: EligibilityDecisionRecord) -> EligibilityDecisionRecord:
        """Appends an immutable eligibility decision record."""
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO eligibility_decisions (
                    decision_id, instance_id, evidence_id, content_version,
                    state, reason_codes, mandatory_assessments_present
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    decision.decision_id,
                    decision.instance_id,
                    decision.evidence_id,
                    decision.content_version,
                    decision.state,
                    json.dumps(decision.reason_codes),
                    decision.mandatory_assessments_present,
                ),
            )
        return decision

    def get_latest_decision(
        self, evidence_id: UUID, content_version: int = 1
    ) -> EligibilityDecisionRecord | None:
        """Reads the derived latest_eligibility_decisions view for (evidence_id, content_version)."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT decision_id, instance_id, evidence_id, content_version,
                       state, reason_codes, mandatory_assessments_present, created_at
                FROM latest_eligibility_decisions
                WHERE evidence_id = ? AND content_version = ?;
                """,
                (evidence_id, content_version),
            )
            row = cur.fetchone()
            if row is None:
                return None
            reasons = json.loads(row[5]) if isinstance(row[5], str) else (row[5] or [])
            return EligibilityDecisionRecord(
                decision_id=row[0],
                instance_id=row[1],
                evidence_id=row[2],
                content_version=row[3],
                state=row[4],
                reason_codes=reasons,
                mandatory_assessments_present=bool(row[6]),
                created_at=row[7],
            )

    def verify_version(
        self,
        evidence_id: UUID,
        content_version: int,
        normalized_passage_hash: str,
    ) -> bool:
        """
        Verifies exact-version integrity:
        1. EvidenceRecord exists for (evidence_id, content_version) with matching hash.
        2. Live parent_chunks or chunks content in DuckDB still hashes to normalized_passage_hash.
        """
        rec = self.get_record(evidence_id)
        if rec is None:
            return False
        if rec.content_version != content_version:
            return False
        if rec.normalized_passage_hash != normalized_passage_hash:
            return False

        # Cross-check live relational chunk content to detect DB tampering
        with self.pool.connection() as conn, conn.cursor() as cur:
            if rec.chunk_id is not None:
                cur.execute("SELECT content FROM chunks WHERE chunk_id = ?;", (rec.chunk_id,))
            elif rec.parent_chunk_id is not None:
                cur.execute(
                    "SELECT content FROM parent_chunks WHERE parent_chunk_id = ?;",
                    (rec.parent_chunk_id,),
                )
            else:
                return False

            row = cur.fetchone()
            if row is None:
                return False
            live_hash = compute_normalized_passage_hash(str(row[0]))
            return live_hash == normalized_passage_hash
