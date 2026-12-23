"""
DuckDB Evidence Registry Service.

Manages canonical EvidenceRecords, query-specific EvidenceInstances,
append-only assessment/decision logs, and exact-version tamper validation.
"""

from __future__ import annotations

import hashlib
import json
import threading
import unicodedata
from collections import OrderedDict
from pathlib import Path
from typing import Any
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

_INITIALIZED_SCHEMAS_LOCK = threading.Lock()
_INITIALIZED_SCHEMAS: set[str] = set()

_RECORDS_CACHE_LOCK = threading.Lock()
_RECORDS_CACHE: OrderedDict[tuple[str, UUID], EvidenceRecord] = OrderedDict()
_MAX_RECORDS_CACHE_SIZE = 4096

_DEFAULT_MIGRATION_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "migrations"
    / "002_raes_evidence_registry.sql"
)
_OPT_MIGRATION_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "migrations"
    / "003_raes_optimized_schema.sql"
)


def compute_normalized_passage_hash(text: str) -> str:
    """Computes deterministic SHA-256 hash over NFKD/whitespace-normalized passage text."""
    normalized = " ".join(unicodedata.normalize("NFKD", text).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class EvidenceRegistry:
    """DuckDB-backed Evidence Registry for versioned evidence tracking and auditability."""

    def __init__(self, pool: DatabasePool) -> None:
        self.pool = pool

    def _db_cache_key(self) -> str:
        db_path_str = str(getattr(self.pool, "db_path", ""))
        if db_path_str == ":memory:":
            return f"mem:{id(self.pool)}"
        return str(Path(db_path_str).resolve())

    def _cache_invalidate_records(self, evidence_ids: list[UUID]) -> None:
        if not evidence_ids:
            return
        db_key = self._db_cache_key()
        with _RECORDS_CACHE_LOCK:
            for ev_id in evidence_ids:
                _RECORDS_CACHE.pop((db_key, ev_id), None)

    def _cache_put_records(self, records: list[EvidenceRecord]) -> None:
        if not records:
            return
        db_key = self._db_cache_key()
        with _RECORDS_CACHE_LOCK:
            for rec in records:
                k = (db_key, rec.evidence_id)
                _RECORDS_CACHE[k] = rec
                _RECORDS_CACHE.move_to_end(k)
            while len(_RECORDS_CACHE) > _MAX_RECORDS_CACHE_SIZE:
                _RECORDS_CACHE.popitem(last=False)

    def invalidate_records_cache(self, document_id: UUID | None = None) -> None:
        """Invalidates cached EvidenceRecords for this database (all or by document_id)."""
        db_key = self._db_cache_key()
        with _RECORDS_CACHE_LOCK:
            keys_to_drop = [
                k
                for k, rec in _RECORDS_CACHE.items()
                if k[0] == db_key and (document_id is None or rec.document_id == document_id)
            ]
            for k in keys_to_drop:
                _RECORDS_CACHE.pop(k, None)

    def ensure_schema(
        self,
        migration_sql_path: Path | str | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Idempotently applies the RAES Evidence Registry DDL once per DB lifetime."""
        sql_path = (
            Path(migration_sql_path) if migration_sql_path is not None else _DEFAULT_MIGRATION_PATH
        )
        db_path_str = str(getattr(self.pool, "db_path", ""))
        cache_key = f"{Path(db_path_str).resolve()}::{sql_path.resolve()}" if db_path_str != ":memory:" else ""
        if not force and cache_key:
            with _INITIALIZED_SCHEMAS_LOCK:
                if cache_key in _INITIALIZED_SCHEMAS:
                    return
        self.pool.init_schema(sql_path)
        if migration_sql_path is None and _OPT_MIGRATION_PATH.exists():
            try:
                opt_sql = _OPT_MIGRATION_PATH.read_text(encoding="utf-8")
                with self.pool.connection() as conn, conn.cursor() as cur:
                    cur.execute(opt_sql)
            except Exception:
                pass
        if cache_key:
            with _INITIALIZED_SCHEMAS_LOCK:
                _INITIALIZED_SCHEMAS.add(cache_key)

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
                    ON CONFLICT (evidence_id) DO UPDATE SET
                        document_id = excluded.document_id,
                        parent_chunk_id = excluded.parent_chunk_id,
                        chunk_id = excluded.chunk_id,
                        content_version = excluded.content_version,
                        source_file_hash = excluded.source_file_hash,
                        normalized_passage_hash = excluded.normalized_passage_hash,
                        publisher_identity = excluded.publisher_identity,
                        origin_uri = excluded.origin_uri,
                        provenance_status = excluded.provenance_status
                    WHERE excluded.content_version > evidence_records.content_version;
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
        self._cache_invalidate_records([r.evidence_id for r in records])
        persisted = self.get_records_batch([r.evidence_id for r in records])
        return [persisted.get(r.evidence_id, r) for r in records]

    def get_record(self, evidence_id: UUID) -> EvidenceRecord | None:
        """Fetches a canonical EvidenceRecord by its evidence_id (read-through cached)."""
        db_key = self._db_cache_key()
        with _RECORDS_CACHE_LOCK:
            cached = _RECORDS_CACHE.get((db_key, evidence_id))
            if cached is not None:
                _RECORDS_CACHE.move_to_end((db_key, evidence_id))
                return cached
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
            rec = EvidenceRecord(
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
        self._cache_put_records([rec])
        return rec

    def get_records_batch(self, evidence_ids: list[UUID]) -> dict[UUID, EvidenceRecord]:
        """Fetches canonical EvidenceRecords for a batch of evidence_ids (read-through cached)."""
        if not evidence_ids:
            return {}
        db_key = self._db_cache_key()
        result: dict[UUID, EvidenceRecord] = {}
        missing: list[UUID] = []
        with _RECORDS_CACHE_LOCK:
            for ev_id in evidence_ids:
                k = (db_key, ev_id)
                cached = _RECORDS_CACHE.get(k)
                if cached is not None:
                    _RECORDS_CACHE.move_to_end(k)
                    result[ev_id] = cached
                else:
                    missing.append(ev_id)
        if not missing:
            return result
        placeholders = ", ".join(["?"] * len(missing))
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT evidence_id, document_id, parent_chunk_id, chunk_id,
                       content_version, source_file_hash, normalized_passage_hash,
                       publisher_identity, origin_uri, provenance_status, created_at
                FROM evidence_records
                WHERE evidence_id IN ({placeholders});
                """,
                tuple(missing),
            )
            rows = cur.fetchall()
        fetched = [
            EvidenceRecord(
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
            for row in rows
        ]
        self._cache_put_records(fetched)
        for rec in fetched:
            result[rec.evidence_id] = rec
        return result

    @staticmethod
    def _instance_params(instances: list[EvidenceInstance]) -> list[tuple[object, ...]]:
        return [
            (
                inst.instance_id,
                inst.query_id,
                inst.evidence_id,
                inst.content_version,
                inst.normalized_passage_hash,
                inst.retrieval_rank,
                json.dumps(inst.retrieval_scores),
            )
            for inst in instances
        ]

    @staticmethod
    def _assessment_params(assessments: list[EvidenceAssessmentRecord]) -> list[tuple[object, ...]]:
        return [
            (
                a.assessment_id,
                a.instance_id,
                a.evidence_id,
                a.assessor_type,
                a.raw_score,
                a.calibrated_score,
                a.uncertainty,
                a.calibration_version,
                json.dumps(a.feature_refs),
                a.availability_state,
            )
            for a in assessments
        ]

    @staticmethod
    def _decision_params(decisions: list[EligibilityDecisionRecord]) -> list[tuple[object, ...]]:
        return [
            (
                d.decision_id,
                d.instance_id,
                d.evidence_id,
                d.content_version,
                d.state,
                json.dumps(d.reason_codes),
                d.mandatory_assessments_present,
            )
            for d in decisions
        ]

    def record_query_audit_batch(
        self,
        *,
        assessments: list[EvidenceAssessmentRecord],
        decisions: list[EligibilityDecisionRecord],
        instances: list[EvidenceInstance],
    ) -> None:
        """Persists assessments, decisions, and instances in a single DuckDB transaction."""
        if not assessments and not decisions and not instances:
            return
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            if assessments:
                cur.executemany(
                    """
                    INSERT INTO evidence_assessments (
                        assessment_id, instance_id, evidence_id, assessor_type,
                        raw_score, calibrated_score, uncertainty, calibration_version,
                        feature_refs, availability_state
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    self._assessment_params(assessments),
                )
            if decisions:
                cur.executemany(
                    """
                    INSERT INTO eligibility_decisions (
                        decision_id, instance_id, evidence_id, content_version,
                        state, reason_codes, mandatory_assessments_present
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    self._decision_params(decisions),
                )
            if instances:
                cur.executemany(
                    """
                    INSERT INTO evidence_instances (
                        instance_id, query_id, evidence_id, content_version,
                        normalized_passage_hash, retrieval_rank, retrieval_scores_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    self._instance_params(instances),
                )

    def create_instances(self, instances: list[EvidenceInstance]) -> list[EvidenceInstance]:
        """Persists query-specific EvidenceInstances in DuckDB in a single batch."""
        if not instances:
            return []
        params = self._instance_params(instances)
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO evidence_instances (
                    instance_id, query_id, evidence_id, content_version,
                    normalized_passage_hash, retrieval_rank, retrieval_scores_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                params,
            )
        return instances

    def record_assessments_batch(
        self, assessments: list[EvidenceAssessmentRecord]
    ) -> list[EvidenceAssessmentRecord]:
        """Appends a batch of risk assessment records in a single transaction."""
        if not assessments:
            return []
        params = self._assessment_params(assessments)
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO evidence_assessments (
                    assessment_id, instance_id, evidence_id, assessor_type,
                    raw_score, calibrated_score, uncertainty, calibration_version,
                    feature_refs, availability_state
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                params,
            )
        return assessments

    def record_assessment(self, assessment: EvidenceAssessmentRecord) -> EvidenceAssessmentRecord:
        """Appends a risk assessment record (append-only)."""
        self.record_assessments_batch([assessment])
        return assessment

    def record_decisions_batch(
        self, decisions: list[EligibilityDecisionRecord]
    ) -> list[EligibilityDecisionRecord]:
        """Appends a batch of immutable eligibility decision records in a single transaction."""
        if not decisions:
            return []
        params = self._decision_params(decisions)
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO eligibility_decisions (
                    decision_id, instance_id, evidence_id, content_version,
                    state, reason_codes, mandatory_assessments_present
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                params,
            )
        return decisions

    def record_decision(self, decision: EligibilityDecisionRecord) -> EligibilityDecisionRecord:
        """Appends an immutable eligibility decision record."""
        self.record_decisions_batch([decision])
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

    def get_decision_for_query(
        self, query_id: UUID, evidence_id: UUID, content_version: int = 1
    ) -> EligibilityDecisionRecord | None:
        """Reads the latest eligibility decision scoped to a specific (query_id, evidence_id, content_version)."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.decision_id, d.instance_id, d.evidence_id, d.content_version,
                       d.state, d.reason_codes, d.mandatory_assessments_present, d.created_at
                FROM eligibility_decisions d
                JOIN evidence_instances i ON d.instance_id = i.instance_id
                WHERE i.query_id = ? AND d.evidence_id = ? AND d.content_version = ?
                ORDER BY d.created_at DESC
                LIMIT 1;
                """,
                (query_id, evidence_id, content_version),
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

    def verify_versions_batch(
        self,
        checks: list[tuple[UUID, int, str]],
        *,
        records_map: dict[UUID, EvidenceRecord] | None = None,
    ) -> dict[UUID, bool]:
        """Batch-verifies exact-version integrity and live chunk hashes in minimal queries."""
        if not checks:
            return {}
        recs = records_map if records_map is not None else self.get_records_batch([c[0] for c in checks])
        results: dict[UUID, bool] = {}
        chunk_ids: list[UUID] = []
        parent_ids: list[UUID] = []
        pending_checks: list[tuple[UUID, str, EvidenceRecord]] = []

        for ev_id, ver, p_hash in checks:
            rec = recs.get(ev_id)
            if rec is None or rec.content_version != ver or rec.normalized_passage_hash != p_hash:
                results[ev_id] = False
                continue
            if rec.chunk_id is not None:
                chunk_ids.append(rec.chunk_id)
                pending_checks.append((ev_id, p_hash, rec))
            elif rec.parent_chunk_id is not None:
                parent_ids.append(rec.parent_chunk_id)
                pending_checks.append((ev_id, p_hash, rec))
            else:
                results[ev_id] = False

        if not pending_checks:
            return results

        chunk_contents: dict[UUID, str] = {}
        parent_contents: dict[UUID, str] = {}
        with self.pool.connection() as conn, conn.cursor() as cur:
            if chunk_ids:
                ph = ", ".join(["?"] * len(chunk_ids))
                cur.execute(f"SELECT chunk_id, content FROM chunks WHERE chunk_id IN ({ph});", tuple(chunk_ids))
                chunk_contents = {r[0]: str(r[1]) for r in cur.fetchall()}
            if parent_ids:
                ph = ", ".join(["?"] * len(parent_ids))
                cur.execute(
                    f"SELECT parent_chunk_id, content FROM parent_chunks WHERE parent_chunk_id IN ({ph});",
                    tuple(parent_ids),
                )
                parent_contents = {r[0]: str(r[1]) for r in cur.fetchall()}

        for ev_id, p_hash, rec in pending_checks:
            if rec.chunk_id is not None:
                raw_content = chunk_contents.get(rec.chunk_id)
            elif rec.parent_chunk_id is not None:
                raw_content = parent_contents.get(rec.parent_chunk_id)
            else:
                raw_content = None
            if raw_content is None:
                results[ev_id] = False
            else:
                results[ev_id] = compute_normalized_passage_hash(raw_content) == p_hash
        return results

    def get_injection_cache_batch(
        self,
        cache_keys: list[str],
    ) -> dict[str, float]:
        """Fetch cached PIGuard raw scores from DuckDB by deterministic cache_key."""
        if not cache_keys:
            return {}
        unique_keys = list(dict.fromkeys(cache_keys))
        try:
            placeholders = ", ".join(["?"] * len(unique_keys))
            with self.pool.connection() as conn, conn.cursor() as cur:
                cur.execute(
                    f"SELECT cache_key, raw_score FROM raes_injection_cache WHERE cache_key IN ({placeholders});",
                    tuple(unique_keys),
                )
                return {str(r[0]): float(r[1]) for r in cur.fetchall()}
        except Exception:
            return {}

    def put_injection_cache_batch(
        self,
        entries: list[tuple[str, str, str, str, float]],
    ) -> None:
        """Persist (cache_key, normalized_passage_hash, model_id, model_revision, raw_score) batch."""
        if not entries:
            return
        try:
            with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT OR IGNORE INTO raes_injection_cache (
                        cache_key, normalized_passage_hash, model_id, model_revision, raw_score
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    entries,
                )
        except Exception:
            pass

    def get_nli_cache_batch(
        self,
        pair_keys: list[str],
    ) -> dict[str, dict[str, float]]:
        """Fetch cached NLI scores from DuckDB by deterministic pair_key."""
        if not pair_keys:
            return {}
        unique_keys = list(dict.fromkeys(pair_keys))
        try:
            placeholders = ", ".join(["?"] * len(unique_keys))
            with self.pool.connection() as conn, conn.cursor() as cur:
                cur.execute(
                    f"SELECT pair_key, entailment, contradiction, neutral FROM raes_nli_cache WHERE pair_key IN ({placeholders});",
                    tuple(unique_keys),
                )
                return {
                    str(r[0]): {
                        "entailment": float(r[1]),
                        "contradiction": float(r[2]),
                        "neutral": float(r[3]),
                    }
                    for r in cur.fetchall()
                }
        except Exception:
            return {}

    def put_nli_cache_batch(
        self,
        entries: list[tuple[str, str, str, float, float, float]],
    ) -> None:
        """Persist (pair_key, model_id, model_revision, entailment, contradiction, neutral) batch."""
        if not entries:
            return
        try:
            with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT OR IGNORE INTO raes_nli_cache (
                        pair_key, model_id, model_revision, entailment, contradiction, neutral
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    entries,
                )
        except Exception:
            pass

    def record_quarantine_event(
        self,
        *,
        quarantine_id: UUID,
        filename: str,
        source_checksum: str | None,
        quarantine_file_path: str,
        detected_threats: list[dict[str, Any]],
        max_severity: str,
    ) -> None:
        """Persist a pre-ingestion quarantine event to DuckDB."""
        try:
            with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO quarantine_events (
                        quarantine_id, filename, source_checksum, quarantine_file_path,
                        detected_threats_json, max_severity, status
                    ) VALUES (?, ?, ?, ?, ?, ?, 'QUARANTINED');
                    """,
                    (
                        quarantine_id,
                        filename,
                        source_checksum,
                        quarantine_file_path,
                        json.dumps(detected_threats),
                        max_severity,
                    ),
                )
        except Exception:
            pass

    def list_quarantine_events(self, status: str = "QUARANTINED") -> list[dict[str, Any]]:
        """List quarantine events from DuckDB."""
        try:
            with self.pool.connection() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT quarantine_id, filename, source_checksum, quarantine_file_path,
                           detected_threats_json, max_severity, status, created_at
                    FROM quarantine_events
                    WHERE status = ?
                    ORDER BY created_at DESC;
                    """,
                    (status,),
                )
                rows = cur.fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                threats = json.loads(r[4]) if isinstance(r[4], str) else (r[4] or [])
                out.append(
                    {
                        "quarantine_id": str(r[0]),
                        "filename": str(r[1]),
                        "source_checksum": r[2],
                        "quarantine_file_path": str(r[3]),
                        "detected_threats": threats,
                        "max_severity": str(r[5]),
                        "status": str(r[6]),
                        "timestamp": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                    }
                )
            return out
        except Exception:
            return []

    def record_query_execution(
        self,
        *,
        query_id: UUID,
        interface: str,
        strategy: str,
        rerank_enabled: bool,
        multi_hop_enabled: bool,
        model_used: str | None,
        fallback_triggered: bool,
        terminal_outcome: str,
        retrieval_ms: float | None,
        rerank_ms: float | None,
        raes_context_ms: float | None,
        generation_ms: float | None,
        total_latency_ms: float | None,
        candidates_count: int = 0,
        selected_parents_count: int = 0,
        withheld: bool = False,
        secrets_redacted_count: int = 0,
        gateway_bundle_hash: str | None = None,
    ) -> None:
        """Persist a completed or failed query execution record for operational telemetry."""
        try:
            with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO query_executions (
                        query_id, interface, strategy, rerank_enabled, multi_hop_enabled,
                        model_used, fallback_triggered, terminal_outcome,
                        retrieval_ms, rerank_ms, raes_context_ms, generation_ms, total_latency_ms,
                        candidates_count, selected_parents_count, withheld, secrets_redacted_count,
                        gateway_bundle_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        query_id,
                        interface,
                        strategy,
                        rerank_enabled,
                        multi_hop_enabled,
                        model_used,
                        fallback_triggered,
                        terminal_outcome,
                        retrieval_ms,
                        rerank_ms,
                        raes_context_ms,
                        generation_ms,
                        total_latency_ms,
                        candidates_count,
                        selected_parents_count,
                        withheld,
                        secrets_redacted_count,
                        gateway_bundle_hash,
                    ),
                )
        except Exception:
            pass

    def get_persistent_latency_summary(self) -> dict[str, Any]:
        """Return persistent latency percentiles and counts from v_operational_latency_summary."""
        try:
            with self.pool.connection() as conn, conn.cursor() as cur:
                cur.execute("SELECT * FROM v_operational_latency_summary;")
                row = cur.fetchone()
            if not row:
                return {}
            return {
                "total_requests": int(row[0] or 0),
                "completed_requests": int(row[1] or 0),
                "withheld_requests": int(row[2] or 0),
                "total_p50_ms": round(float(row[3]), 2) if row[3] is not None else None,
                "total_p95_ms": round(float(row[4]), 2) if row[4] is not None else None,
                "total_mean_ms": round(float(row[5]), 2) if row[5] is not None else None,
                "retrieval_p50_ms": round(float(row[6]), 2) if row[6] is not None else None,
                "rerank_p50_ms": round(float(row[7]), 2) if row[7] is not None else None,
                "raes_p50_ms": round(float(row[8]), 2) if row[8] is not None else None,
                "generation_p50_ms": round(float(row[9]), 2) if row[9] is not None else None,
            }
        except Exception:
            return {}
