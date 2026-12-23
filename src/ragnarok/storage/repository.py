"""
Relational Repository Subsystem.

Provides atomic transactional persistence and metadata queries for documents,
parent chunks, child chunks, and processing jobs using Psycopg 3.
Enforces zero orphaned records, cascading deletes, and unique ordering constraints.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import structlog

from ragnarok.core.models import (
    ChildChunk,
    Document,
    DocumentStatus,
    JobStage,
    ParentChunk,
    ProcessingJob,
)
from ragnarok.storage.database import DatabasePool

logger = structlog.get_logger(__name__)

_PARENT_CACHE_LOCK = threading.Lock()
_PARENT_CACHE: OrderedDict[tuple[str, UUID], ParentChunk] = OrderedDict()
_MAX_PARENT_CACHE_SIZE = 4096


def compute_vector_key(chunk_id: UUID) -> int:
    """Return a deterministic 63-bit integer key for USearch from chunk_id."""
    return int.from_bytes(chunk_id.bytes[:8], "big") & ((1 << 63) - 1)


def ensure_duckdb_indexing_columns(pool: DatabasePool) -> None:
    """Idempotently add vector_key and index_status columns on existing DuckDB files."""
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        )
        tables = {row[0] for row in cur.fetchall()}
        if "documents" in tables:
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS index_status TEXT DEFAULT 'pending'")
        if "chunks" in tables:
            cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS vector_key UBIGINT")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_vector_key ON chunks(vector_key)")
            cur.execute("SELECT chunk_id FROM chunks WHERE vector_key IS NULL")
            missing_rows = cur.fetchall()
            if missing_rows:
                cur.executemany(
                    "UPDATE chunks SET vector_key = ? WHERE chunk_id = ?",
                    [(compute_vector_key(r[0]), r[0]) for r in missing_rows],
                )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        cur.execute("INSERT OR IGNORE INTO schema_migrations (version) VALUES (1)")


class RelationalRepository:
    """
    Data access layer for DuckDB metadata store.
    Encapsulates all SQL queries and manages atomic transactional boundaries.
    """

    def __init__(self, pool: DatabasePool) -> None:
        self.pool = pool

    def _db_cache_key(self) -> str:
        db_path_str = str(getattr(self.pool, "db_path", ""))
        if db_path_str == ":memory:":
            return f"mem:{id(self.pool)}"
        return str(Path(db_path_str).resolve())

    def _invalidate_parent_cache(
        self,
        *,
        document_id: UUID | None = None,
        parent_chunk_id: UUID | None = None,
    ) -> None:
        db_key = self._db_cache_key()
        with _PARENT_CACHE_LOCK:
            keys_to_drop = [
                k
                for k, p in _PARENT_CACHE.items()
                if k[0] == db_key
                and (
                    (document_id is None and parent_chunk_id is None)
                    or (document_id is not None and p.document_id == document_id)
                    or (parent_chunk_id is not None and p.parent_chunk_id == parent_chunk_id)
                )
            ]
            for k in keys_to_drop:
                _PARENT_CACHE.pop(k, None)

    def get_document_by_checksum(self, checksum: str) -> Document | None:
        """Looks up a document by its cryptographic SHA-256 checksum."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, filename, raw_file_path, parsed_file_path,
                       file_type, file_size_bytes, checksum, status, created_at
                FROM documents
                WHERE checksum = %s;
                """,
                (checksum,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return Document(
                document_id=row[0],
                filename=row[1],
                raw_file_path=row[2],
                parsed_file_path=row[3],
                file_type=row[4],
                file_size_bytes=row[5],
                checksum=row[6],
                status=row[7],
                created_at=row[8],
            )

    def get_document(self, document_id: UUID) -> Document | None:
        """Retrieves a document record by its primary key UUID."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, filename, raw_file_path, parsed_file_path,
                       file_type, file_size_bytes, checksum, status, created_at
                FROM documents
                WHERE document_id = %s;
                """,
                (document_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return Document(
                document_id=row[0],
                filename=row[1],
                raw_file_path=row[2],
                parsed_file_path=row[3],
                file_type=row[4],
                file_size_bytes=row[5],
                checksum=row[6],
                status=row[7],
                created_at=row[8],
            )

    def get_document_by_filename(self, filename: str) -> Document | None:
        """Looks up a document record by its exact filename."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, filename, raw_file_path, parsed_file_path,
                       file_type, file_size_bytes, checksum, status, created_at
                FROM documents
                WHERE filename = ?;
                """,
                (filename,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return Document(
                document_id=row[0],
                filename=row[1],
                raw_file_path=row[2],
                parsed_file_path=row[3],
                file_type=row[4],
                file_size_bytes=row[5],
                checksum=row[6],
                status=row[7],
                created_at=row[8],
            )

    def list_all_documents(self) -> list[Document]:
        """Lists all document records ordered by creation date."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, filename, raw_file_path, parsed_file_path,
                       file_type, file_size_bytes, checksum, status, created_at
                FROM documents
                ORDER BY created_at DESC;
                """
            )
            rows = cur.fetchall()
            return [
                Document(
                    document_id=row[0],
                    filename=row[1],
                    raw_file_path=row[2],
                    parsed_file_path=row[3],
                    file_type=row[4],
                    file_size_bytes=row[5],
                    checksum=row[6],
                    status=row[7],
                    created_at=row[8],
                )
                for row in rows
            ]

    def get_documents_by_ids(self, document_ids: list[UUID]) -> dict[UUID, Document]:
        """Retrieves document records matching a list of document UUIDs."""
        if not document_ids:
            return {}
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, filename, raw_file_path, parsed_file_path,
                       file_type, file_size_bytes, checksum, status, created_at
                FROM documents
                WHERE document_id = ANY(%s);
                """,
                (document_ids,),
            )
            rows = cur.fetchall()
            return {
                row[0]: Document(
                    document_id=row[0],
                    filename=row[1],
                    raw_file_path=row[2],
                    parsed_file_path=row[3],
                    file_type=row[4],
                    file_size_bytes=row[5],
                    checksum=row[6],
                    status=row[7],
                    created_at=row[8],
                )
                for row in rows
            }

    def query_chunk_ids_by_metadata(
        self,
        document_id: UUID | None = None,
        min_chunk_index: int | None = None,
        max_chunk_index: int | None = None,
        chunk_index: int | None = None,
    ) -> list[UUID]:
        """
        Queries matching child chunk UUIDs filtered by document_id and chunk_index constraints.
        Used for metadata filtering and generating TurboVec integer allowlists.
        """
        clauses: list[str] = []
        params: list[Any] = []

        if document_id is not None:
            clauses.append("document_id = ?")
            params.append(document_id)

        if chunk_index is not None:
            clauses.append("chunk_index = ?")
            params.append(chunk_index)
        else:
            if min_chunk_index is not None:
                clauses.append("chunk_index >= ?")
                params.append(min_chunk_index)
            if max_chunk_index is not None:
                clauses.append("chunk_index <= ?")
                params.append(max_chunk_index)

        where_part = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT chunk_id FROM chunks {where_part} ORDER BY chunk_index ASC;"

        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall()
            return [cast(UUID, row[0]) for row in rows]

    def insert_document(self, doc: Document) -> Document:
        """
        Inserts a new document record.
        Returns the inserted Document with populated created_at timestamp.
        """
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (
                    document_id, filename, raw_file_path, parsed_file_path,
                    file_type, file_size_bytes, checksum, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING created_at;
                """,
                (
                    doc.document_id,
                    doc.filename,
                    doc.raw_file_path,
                    doc.parsed_file_path,
                    doc.file_type,
                    doc.file_size_bytes,
                    doc.checksum,
                    doc.status,
                ),
            )
            row = cur.fetchone()
            if row is not None:
                doc.created_at = row[0]
        return doc

    def update_document_status(
        self,
        document_id: UUID,
        status: DocumentStatus,
        parsed_file_path: str | None = None,
    ) -> None:
        """Updates document status and optionally the parsed markdown file path."""
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            if parsed_file_path is not None:
                cur.execute(
                    """
                    UPDATE documents
                    SET status = %s, parsed_file_path = %s
                    WHERE document_id = %s;
                    """,
                    (status, parsed_file_path, document_id),
                )
            else:
                cur.execute(
                    """
                    UPDATE documents
                    SET status = %s
                    WHERE document_id = %s;
                    """,
                    (status, document_id),
                )

    def delete_document(self, document_id: UUID) -> bool:
        """
        Deletes a document from the database and cascades deletion
        to child chunks, parent chunks, and processing jobs.
        """
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE document_id = ?;", (document_id,))
            cur.execute("DELETE FROM parent_chunks WHERE document_id = ?;", (document_id,))
            cur.execute("DELETE FROM processing_jobs WHERE document_id = ?;", (document_id,))
            cur.execute("DELETE FROM documents WHERE document_id = ?;", (document_id,))
            deleted = cur.rowcount > 0
        self._invalidate_parent_cache(document_id=document_id)
        return deleted

    def create_processing_job(
        self,
        document_id: UUID,
        stage: JobStage = "queued",
    ) -> ProcessingJob:
        """Creates an initial processing job record."""
        job = ProcessingJob(document_id=document_id, stage=stage)
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO processing_jobs (
                    job_id, document_id, stage, error_message
                )
                VALUES (%s, %s, %s, %s)
                RETURNING started_at;
                """,
                (job.job_id, job.document_id, job.stage, job.error_message),
            )
            row = cur.fetchone()
            if row is not None:
                job.started_at = row[0]
        return job

    def update_job_stage(
        self,
        job_id: UUID,
        stage: JobStage,
        error_message: str | None = None,
        completed: bool = False,
    ) -> None:
        """Updates processing job stage, error messages, and completion timestamp."""
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            if completed or stage in ("completed", "failed"):
                cur.execute(
                    """
                    UPDATE processing_jobs
                    SET stage = %s, error_message = %s, completed_at = NOW()
                    WHERE job_id = %s;
                    """,
                    (stage, error_message, job_id),
                )
            else:
                cur.execute(
                    """
                    UPDATE processing_jobs
                    SET stage = %s, error_message = %s
                    WHERE job_id = %s;
                    """,
                    (stage, error_message, job_id),
                )

    def get_job(self, job_id: UUID) -> ProcessingJob | None:
        """Retrieves a processing job record by its job_id."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT job_id, document_id, stage, error_message, started_at, completed_at
                FROM processing_jobs
                WHERE job_id = %s;
                """,
                (job_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return ProcessingJob(
                job_id=row[0],
                document_id=row[1],
                stage=row[2],
                error_message=row[3],
                started_at=row[4],
                completed_at=row[5],
            )

    def get_jobs_for_document(self, document_id: UUID) -> list[ProcessingJob]:
        """Retrieves all processing jobs for a specific document."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT job_id, document_id, stage, error_message, started_at, completed_at
                FROM processing_jobs
                WHERE document_id = %s
                ORDER BY started_at ASC;
                """,
                (document_id,),
            )
            rows = cur.fetchall()
            return [
                ProcessingJob(
                    job_id=row[0],
                    document_id=row[1],
                    stage=row[2],
                    error_message=row[3],
                    started_at=row[4],
                    completed_at=row[5],
                )
                for row in rows
            ]

    def persist_chunks_atomically(
        self,
        document_id: UUID,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        job_id: UUID | None = None,
        simulate_failure_at_chunk: int | None = None,
    ) -> None:
        """
        Persists parent chunks and child chunks in a single atomic database transaction.
        If any chunk insertion fails, the entire transaction rolls back completely to prevent
        orphaned records.

        Parameters:
            document_id: UUID of the source document.
            parent_chunks: Ordered list of ParentChunk entities.
            child_chunks: Ordered list of ChildChunk entities with parent_chunk_id pointers.
            job_id: Optional processing job ID to update to 'chunking' stage upon commit.
            simulate_failure_at_chunk: Optional index to simulate an error for chaos testing.
        """
        from ragnarok.evidence.registry import compute_normalized_passage_hash

        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            if parent_chunks:
                cur.executemany(
                    """
                    INSERT INTO parent_chunks (
                        parent_chunk_id, document_id, content, parent_index, heading_path,
                        token_count, normalized_passage_hash, content_kind
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    [
                        (
                            parent.parent_chunk_id,
                            parent.document_id,
                            parent.content,
                            parent.parent_index,
                            parent.heading_path,
                            max(1, len(parent.content.split())),
                            compute_normalized_passage_hash(parent.content),
                            "code" if "```" in parent.content else "prose",
                        )
                        for parent in parent_chunks
                    ],
                )

            if child_chunks:
                if simulate_failure_at_chunk is None:
                    cur.executemany(
                        """
                        INSERT INTO chunks (
                            chunk_id, document_id, parent_chunk_id, content, chunk_index, heading_path,
                            token_count, vector_key
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        [
                            (
                                child.chunk_id,
                                child.document_id,
                                child.parent_chunk_id,
                                child.content,
                                child.chunk_index,
                                child.heading_path,
                                max(1, len(child.content.split())),
                                compute_vector_key(child.chunk_id),
                            )
                            for child in child_chunks
                        ],
                    )
                else:
                    for i, child in enumerate(child_chunks):
                        if i == simulate_failure_at_chunk:
                            raise RuntimeError(
                                f"Simulated failure at chunk index {i} during atomic persistence"
                            )

                        cur.execute(
                            """
                            INSERT INTO chunks (
                                chunk_id, document_id, parent_chunk_id, content, chunk_index, heading_path,
                                token_count, vector_key
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                            """,
                            (
                                child.chunk_id,
                                child.document_id,
                                child.parent_chunk_id,
                                child.content,
                                child.chunk_index,
                                child.heading_path,
                                max(1, len(child.content.split())),
                                compute_vector_key(child.chunk_id),
                            ),
                        )

            if job_id is not None:
                cur.execute(
                    """
                    UPDATE processing_jobs
                    SET stage = 'chunking'
                    WHERE job_id = %s;
                    """,
                    (job_id,),
                )

        logger.info(
            "Persisted chunks atomically",
            document_id=str(document_id),
            parent_count=len(parent_chunks),
            child_count=len(child_chunks),
        )

    def get_parent_chunks(self, document_id: UUID) -> list[ParentChunk]:
        """Retrieves all parent chunks for a document, ordered by parent_index."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT parent_chunk_id, document_id, content, parent_index, heading_path
                FROM parent_chunks
                WHERE document_id = %s
                ORDER BY parent_index ASC;
                """,
                (document_id,),
            )
            rows = cur.fetchall()
            return [
                ParentChunk(
                    parent_chunk_id=row[0],
                    document_id=row[1],
                    content=row[2],
                    parent_index=row[3],
                    heading_path=cast(list[str], row[4] or []),
                )
                for row in rows
            ]

    def get_child_chunks(self, document_id: UUID) -> list[ChildChunk]:
        """Retrieves all child chunks for a document, ordered by chunk_index."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, document_id, parent_chunk_id, content, chunk_index, heading_path
                FROM chunks
                WHERE document_id = %s
                ORDER BY chunk_index ASC;
                """,
                (document_id,),
            )
            rows = cur.fetchall()
            return [
                ChildChunk(
                    chunk_id=row[0],
                    document_id=row[1],
                    parent_chunk_id=row[2],
                    content=row[3],
                    chunk_index=row[4],
                    heading_path=cast(list[str], row[5] or []),
                )
                for row in rows
            ]

    def get_all_child_chunks(self) -> list[ChildChunk]:
        """Retrieves all child chunks across all documents, ordered by document_id and chunk_index."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, document_id, parent_chunk_id, content, chunk_index, heading_path
                FROM chunks
                ORDER BY document_id ASC, chunk_index ASC;
                """
            )
            rows = cur.fetchall()
            return [
                ChildChunk(
                    chunk_id=row[0],
                    document_id=row[1],
                    parent_chunk_id=row[2],
                    content=row[3],
                    chunk_index=row[4],
                    heading_path=cast(list[str], row[5] or []),
                )
                for row in rows
            ]

    def get_document_index_keys(self, document_id: UUID) -> tuple[list[int], list[UUID]]:
        """Return (vector_keys, chunk_ids) for a document prior to cascading deletion."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT vector_key, chunk_id FROM chunks WHERE document_id = %s;",
                (document_id,),
            )
            rows = cur.fetchall()
            vector_keys = [
                int(r[0]) if r[0] is not None else compute_vector_key(r[1])
                for r in rows
            ]
            chunk_ids = [r[1] for r in rows]
            return vector_keys, chunk_ids

    def update_document_index_status(self, document_id: UUID, index_status: str) -> None:
        """Update incremental indexing sync status for a document."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE documents SET index_status = %s, updated_at = CURRENT_TIMESTAMP WHERE document_id = %s;",
                (index_status, document_id),
            )

    def get_child_chunks_by_vector_keys(self, vector_keys: list[int]) -> dict[int, ChildChunk]:
        """Hydrate ChildChunk objects matching USearch uint64 vector keys."""
        if not vector_keys:
            return {}
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT vector_key, chunk_id, document_id, parent_chunk_id, content, chunk_index, heading_path
                FROM chunks
                WHERE vector_key = ANY(%s);
                """,
                (vector_keys,),
            )
            rows = cur.fetchall()
            return {
                int(row[0]): ChildChunk(
                    chunk_id=row[1],
                    document_id=row[2],
                    parent_chunk_id=row[3],
                    content=row[4],
                    chunk_index=row[5],
                    heading_path=cast(list[str], row[6] or []),
                )
                for row in rows
            }

    def get_chunks_by_ids(self, chunk_ids: list[UUID]) -> dict[UUID, ChildChunk]:
        """Retrieves child chunks matching a list of chunk UUIDs."""
        if not chunk_ids:
            return {}
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, document_id, parent_chunk_id, content, chunk_index, heading_path
                FROM chunks
                WHERE chunk_id = ANY(%s);
                """,
                (chunk_ids,),
            )
            rows = cur.fetchall()
            return {
                row[0]: ChildChunk(
                    chunk_id=row[0],
                    document_id=row[1],
                    parent_chunk_id=row[2],
                    content=row[3],
                    chunk_index=row[4],
                    heading_path=cast(list[str], row[5] or []),
                )
                for row in rows
            }

    def get_parent_chunks_by_ids(self, parent_chunk_ids: list[UUID]) -> dict[UUID, ParentChunk]:
        """Retrieves parent chunks matching a list of parent chunk UUIDs (read-through cached)."""
        if not parent_chunk_ids:
            return {}
        db_key = self._db_cache_key()
        result: dict[UUID, ParentChunk] = {}
        missing: list[UUID] = []
        with _PARENT_CACHE_LOCK:
            for pid in parent_chunk_ids:
                k = (db_key, pid)
                cached = _PARENT_CACHE.get(k)
                if cached is not None:
                    _PARENT_CACHE.move_to_end(k)
                    result[pid] = cached
                else:
                    missing.append(pid)
        if not missing:
            return result
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT parent_chunk_id, document_id, content, parent_index, heading_path
                FROM parent_chunks
                WHERE parent_chunk_id = ANY(%s);
                """,
                (missing,),
            )
            rows = cur.fetchall()
        fetched = [
            ParentChunk(
                parent_chunk_id=row[0],
                document_id=row[1],
                content=row[2],
                parent_index=row[3],
                heading_path=cast(list[str], row[4] or []),
            )
            for row in rows
        ]
        with _PARENT_CACHE_LOCK:
            for p in fetched:
                k = (db_key, p.parent_chunk_id)
                _PARENT_CACHE[k] = p
                _PARENT_CACHE.move_to_end(k)
                result[p.parent_chunk_id] = p
            while len(_PARENT_CACHE) > _MAX_PARENT_CACHE_SIZE:
                _PARENT_CACHE.popitem(last=False)
        return result

    def delete_parent_chunk(self, parent_chunk_id: UUID) -> bool:
        """
        Deletes a parent chunk from the database and cascades deletion
        to all associated child chunks.
        """
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE parent_chunk_id = ?;", (parent_chunk_id,))
            cur.execute("DELETE FROM parent_chunks WHERE parent_chunk_id = ?;", (parent_chunk_id,))
            deleted = cur.rowcount > 0
        self._invalidate_parent_cache(parent_chunk_id=parent_chunk_id)
        return deleted
