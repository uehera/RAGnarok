"""
Ingestion Pipeline Coordinator Subsystem.

Coordinates end-to-end processing across all 5 stages of the ingestion pipeline:
- Stage 1: Validation, Deduplication & Staging (StagingService)
- Stage 2: Document Layout Parsing (DocumentParser)
- Stage 3: Two-Stage Parent-Child Chunking (TwoStageChunker)
- Stage 4: Atomic Relational Persistence (RelationalRepository)
- Stage 5: Dual Indexing Subsystem (ReindexService)
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from uuid import UUID

import structlog

from ragnarok.core.config import AppConfig
from ragnarok.core.exceptions import RaesUnavailableError
from ragnarok.core.models import Document
from ragnarok.evidence.registry import EvidenceRegistry
from ragnarok.indexing.reindexer import ReindexService
from ragnarok.ingestion.chunker import TwoStageChunker
from ragnarok.ingestion.parser import DocumentParser
from ragnarok.ingestion.staging import StagingService
from ragnarok.storage.repository import RelationalRepository

logger = structlog.get_logger(__name__)


class IngestionPipeline:
    """
    Coordinates document onboarding through all ingestion, chunking, and indexing stages.
    """

    def __init__(
        self,
        repository: RelationalRepository,
        config: AppConfig,
        staging_service: StagingService | None = None,
        parser: DocumentParser | None = None,
        chunker: TwoStageChunker | None = None,
        reindexer: ReindexService | None = None,
    ) -> None:
        self.repository = repository
        self.config = config
        try:
            from ragnarok.evidence import EvidenceRegistry

            if getattr(repository, "pool", None) is not None:
                EvidenceRegistry(repository.pool).ensure_schema()
        except Exception:
            pass
        self.staging_service = (
            staging_service
            if staging_service is not None
            else StagingService(
                repository=repository,
                staging_dir=config.ingestion.staging_directory,
                raw_dir=config.ingestion.raw_directory,
                parsed_dir=config.ingestion.parsed_directory,
                supported_formats=config.ingestion.supported_formats,
            )
        )
        self.parser = (
            parser
            if parser is not None
            else DocumentParser(
                repository=repository,
                parsed_dir=config.ingestion.parsed_directory,
            )
        )
        if chunker is not None:
            self.chunker = chunker
        else:
            from ragnarok.guardrails.document_guard import DocumentSecurityGuard

            doc_guard = (
                DocumentSecurityGuard(config=config.guardrails)
                if config.guardrails.enabled and config.guardrails.enable_document_guard
                else None
            )
            self.chunker = TwoStageChunker(
                config=config.chunking,
                model_name=config.embedding.model,
                document_guard=doc_guard,
            )
        self.reindexer = (
            reindexer
            if reindexer is not None
            else ReindexService(
                repository=repository,
                config=config,
            )
        )

    def process_file(
        self,
        file_path: Path,
        original_filename: str | None = None,
    ) -> tuple[Document | None, bool]:
        """
        Processes a single file through Stages 1 to 4:
        - Stages and calculates SHA-256 hash.
        - If already fully chunked in DuckDB, safely skips as duplicate.
        - Otherwise parses layout to Markdown (Stage 2).
        - Generates parent and child chunks (Stage 3).
        - Atomically persists chunks to DuckDB (Stage 4).

        Returns:
            tuple[Document | None, bool]: (document, is_duplicate)
        """
        # Stage 1: Validation, Deduplication & Staging
        staged_path = self.staging_service.stage_file(file_path)
        result = self.staging_service.process_file(
            staged_path,
            original_filename=original_filename,
        )

        job_id: UUID | None = None
        if result.is_duplicate:
            existing_doc_id = result.existing_document_id
            if existing_doc_id is not None:
                existing_chunks = self.repository.query_chunk_ids_by_metadata(
                    document_id=existing_doc_id
                )
                if existing_chunks:
                    # Genuinely already fully ingested and chunked
                    existing_doc = self.repository.get_document(existing_doc_id)
                    return existing_doc, True

                existing_doc = self.repository.get_document(existing_doc_id)
                if existing_doc is not None and existing_doc.status == "failed":
                    # Previously failed/quarantined document: do not re-resume or duplicate quarantine
                    return existing_doc, True

                # Document was previously staged but never chunked! Resume processing it.
                doc_id = existing_doc_id
                jobs = self.repository.get_jobs_for_document(doc_id)
                job_id = jobs[-1].job_id if jobs else None
            else:
                return None, True
        else:
            if result.document is None:
                return None, False
            doc_id = result.document.document_id
            job_id = result.job.job_id if result.job else None

        # Stage 2: Layout Parsing
        updated_doc, parsed_markdown_path = self.parser.parse_document(
            document_id=doc_id,
            job_id=job_id,
        )

        # Stage 3: Two-Stage Parent-Child Chunking
        markdown_content = parsed_markdown_path.read_text(encoding="utf-8")
        try:
            parent_chunks, child_chunks = self.chunker.chunk_markdown(
                markdown_content=markdown_content,
                document_id=doc_id,
                source_name=updated_doc.filename if updated_doc else (original_filename or file_path.name),
            )
        except Exception as exc:
            if exc.__class__.__name__ == "DocumentSecurityError":
                parent_chunks, child_chunks = [], []
            else:
                raise

        if not parent_chunks and not child_chunks:
            logger.warning(
                "Document produced no chunks (quarantined or empty); skipping relational persistence",
                document_id=str(doc_id),
                file_path=str(file_path),
            )
            self.repository.update_document_status(doc_id, status="failed")
            if job_id is not None:
                self.repository.update_job_stage(
                    job_id=job_id,
                    stage="failed",
                    error_message="Quarantined: malicious prompt injection directive",
                    completed=True,
                )
            if updated_doc is not None:
                updated_doc.status = "failed"
                raw_file = Path(updated_doc.raw_file_path)
                if raw_file.exists():
                    with contextlib.suppress(Exception):
                        raw_file.unlink()
            # Cleanup intermediate parsed artifact so quarantined malware is not kept in parsed directory
            if parsed_markdown_path.exists():
                with contextlib.suppress(Exception):
                    parsed_markdown_path.unlink()
            return updated_doc, False

        # Stage 4: Atomic Relational Persistence
        self.repository.persist_chunks_atomically(
            document_id=doc_id,
            parent_chunks=parent_chunks,
            child_chunks=child_chunks,
            job_id=job_id,
        )

        # Stage 4b: Register versioned EvidenceRecords in DuckDB Evidence Registry
        if updated_doc is not None:
            try:
                registry = EvidenceRegistry(self.repository.pool)
                registry.ensure_schema()
                registry.register_document_evidence(
                    document=updated_doc,
                    parent_chunks=parent_chunks,
                    child_chunks=child_chunks,
                )
            except Exception as reg_exc:
                if self.config.raes.enabled:
                    logger.error(
                        "EvidenceRegistry registration failed while RAES is enabled",
                        document_id=str(doc_id),
                        error_type=type(reg_exc).__name__,
                    )
                    if job_id is not None:
                        with contextlib.suppress(Exception):
                            self.repository.update_job_stage(
                                job_id=job_id,
                                stage="failed",
                                error_message="EvidenceRegistry registration failed",
                                completed=True,
                            )
                    raise RaesUnavailableError(
                        "EvidenceRegistry registration failed during document ingestion.",
                        context={
                            "document_id": str(doc_id),
                            "error_type": type(reg_exc).__name__,
                        },
                    ) from reg_exc
                logger.warning(
                    "EvidenceRegistry registration skipped",
                    document_id=str(doc_id),
                    error=str(reg_exc),
                )

        logger.info(
            "Document ingested, chunked, and persisted to relational store",
            document_id=str(doc_id),
            parent_chunks=len(parent_chunks),
            child_chunks=len(child_chunks),
        )

        return updated_doc, False

    def reindex(self) -> int:
        """Stage 5: Builds BM25s and TurboVec indexes from all chunks in DuckDB."""
        return self.reindexer.reindex_all()

    def reindex_document(self, document_id: UUID) -> int:
        """Stage 5: Incrementally updates BM25s and TurboVec indexes for a newly ingested document."""
        return self.reindexer.reindex_document(document_id)
