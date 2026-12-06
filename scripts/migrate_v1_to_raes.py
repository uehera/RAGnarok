"""
Idempotent DuckDB Migration & Backfill Script: v1.0.0 -> RAES Evidence Registry.

Applies scripts/migrations/002_raes_evidence_registry.sql and backfills
canonical EvidenceRecords for all existing documents, parent_chunks, and chunks.
Creates a timestamped database backup before mutating a file-backed DuckDB.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import structlog

from ragnarok.evidence.registry import EvidenceRegistry
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository

logger = structlog.get_logger(__name__)


def backfill_evidence_registry(
    db_path: str | Path = "data/db/ragnarok.duckdb", backup: bool = True
) -> int:
    """Applies schema migration 002 and backfills EvidenceRecords idempotently."""
    path_str = str(db_path)
    if backup and path_str != ":memory:" and Path(path_str).exists():
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        backup_path = Path(f"{path_str}.bak.{ts}")
        shutil.copy2(path_str, backup_path)
        logger.info("Created DuckDB backup", backup_path=str(backup_path))

    with DatabasePool(db_path=path_str) as pool:
        registry = EvidenceRegistry(pool)
        registry.ensure_schema()

        repo = RelationalRepository(pool)
        docs = repo.list_all_documents()
        total_registered = 0

        for doc in docs:
            parents = repo.get_parent_chunks(doc.document_id)
            children = repo.get_child_chunks(doc.document_id)
            if not parents and not children:
                continue
            records = registry.register_document_evidence(
                document=doc,
                parent_chunks=parents,
                child_chunks=children,
                provenance_status="UNKNOWN",
            )
            total_registered += len(records)

        logger.info(
            "Completed RAES Evidence Registry backfill",
            documents=len(docs),
            evidence_records=total_registered,
        )
        return total_registered


if __name__ == "__main__":
    count = backfill_evidence_registry()
    print(f"Backfilled {count} EvidenceRecords into DuckDB Evidence Registry.")
