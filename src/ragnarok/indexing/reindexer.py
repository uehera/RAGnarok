"""
Standalone Re-Indexing Subsystem.

Rebuilds BM25s lexical inverted index and TurboVec dense vector index directly
from DuckDB child chunk text without re-parsing raw source files.
Finalizes processing job lifecycles with state transitions to COMPLETED.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID

import structlog

from ragnarok.core.config import AppConfig, load_config, resolve_repo_path
from ragnarok.core.models import ChildChunk
from ragnarok.indexing.dense import DenseIndex, EmbedderProtocol
from ragnarok.indexing.lexical import LexicalIndex
from ragnarok.indexing.tantivy_lexical import TantivyLexicalIndex
from ragnarok.indexing.usearch_dense import USearchDenseIndex
from ragnarok.storage.repository import RelationalRepository, ensure_duckdb_indexing_columns

logger = structlog.get_logger(__name__)


class ReindexService:
    """
    Coordinates standalone regeneration of both lexical and dense indexes.
    Sources text exclusively from DuckDB chunks table.
    """

    def __init__(
        self,
        repository: RelationalRepository,
        config: AppConfig | None = None,
        bm25_index_dir: Path | str = "data/indexes/bm25",
        dense_index_dir: Path | str = "data/indexes/dense",
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.repository = repository
        self.config = config if config is not None else AppConfig()
        self.bm25_index_dir = resolve_repo_path(bm25_index_dir)
        self.dense_index_dir = resolve_repo_path(dense_index_dir)
        self.tantivy_dir = resolve_repo_path(self.config.indexing.tantivy_dir)
        self.usearch_path = resolve_repo_path(self.config.indexing.usearch_path)
        self.embedder = embedder

        self.bm25_index_dir.mkdir(parents=True, exist_ok=True)
        self.dense_index_dir.mkdir(parents=True, exist_ok=True)
        self.tantivy_dir.mkdir(parents=True, exist_ok=True)
        self.usearch_path.parent.mkdir(parents=True, exist_ok=True)
        ensure_duckdb_indexing_columns(self.repository.pool)

    def reindex_all(self, job_id: UUID | None = None) -> int:
        """
        Executes complete re-indexing across all child chunks in DuckDB:
        1. Reads finalized child chunks from DuckDB.
        2. Transitions processing job to 'indexing' if job_id is provided.
        3. Builds BM25s index and serializes to data/indexes/bm25/.
        4. Builds TurboVec dense index and serializes to data/indexes/dense/.
        5. Marks processing job 'completed' with completed_at timestamp.

        Returns:
            int: Number of chunks indexed.
        """
        if job_id is not None:
            self.repository.update_job_stage(job_id=job_id, stage="indexing")

        chunks = self.repository.get_all_child_chunks()
        logger.info(
            "Retrieved child chunks from DuckDB for re-indexing",
            count=len(chunks),
            backend=self.config.indexing.backend,
        )

        if self.config.indexing.backend == "tantivy_usearch" and not self.config.raes.enabled:
            tantivy_idx = TantivyLexicalIndex(index_dir=self.tantivy_dir)
            tantivy_idx.build(chunks)
            usearch_idx = USearchDenseIndex(
                config=self.config.dense_retrieval,
                index_path=self.usearch_path,
                dtype=self.config.indexing.usearch_dtype,
                embedder=self.embedder,
                load_existing=False,
            )
            usearch_idx.build(chunks)
        else:
            # 1. Build and save legacy BM25s lexical index
            lexical_idx = LexicalIndex(config=self.config.lexical_retrieval)
            lexical_idx.build(chunks)
            lexical_idx.save(self.bm25_index_dir)

            # 2. Build and save legacy TurboVec dense index
            dense_idx = DenseIndex(
                config=self.config.dense_retrieval,
                embedder=self.embedder,
            )
            dense_idx.build(chunks)
            dense_idx.save(self.dense_index_dir)

        for doc_id in {c.document_id for c in chunks}:
            self.repository.update_document_index_status(doc_id, "indexed")

        # 3. Finalize processing job
        if job_id is not None:
            self.repository.update_job_stage(
                job_id=job_id,
                stage="completed",
                completed=True,
            )

        logger.info("Successfully completed full dual re-indexing", count=len(chunks))
        return len(chunks)

    def reindex_document(self, document_id: UUID, job_id: UUID | None = None) -> int:
        """
        Incrementally indexes chunks for a newly ingested document into existing search indexes.
        Avoids full re-embedding of historical documents.

        1. Fetches child chunks for the target document.
        2. Loads existing TurboVec index from disk (or falls back to full build if empty/missing).
        3. Embeds ONLY the new child chunks and appends them to TurboVec.
        4. Rebuilds BM25s lexical index across all chunks (fast, < 50ms).
        5. Updates job stage to 'completed'.

        Returns:
            int: Total number of chunks in the updated index.
        """
        if job_id is not None:
            self.repository.update_job_stage(job_id=job_id, stage="indexing")

        new_chunks = self.repository.get_child_chunks(document_id)
        if not new_chunks:
            if job_id is not None:
                self.repository.update_job_stage(job_id=job_id, stage="completed", completed=True)
            all_chunks = self.repository.get_all_child_chunks()
            return len(all_chunks)

        if self.config.indexing.backend == "tantivy_usearch" and not self.config.raes.enabled:
            tantivy_idx = TantivyLexicalIndex(index_dir=self.tantivy_dir)
            tantivy_idx.delete_document(document_id)
            tantivy_idx.add_chunks(new_chunks)

            usearch_idx = USearchDenseIndex(
                config=self.config.dense_retrieval,
                index_path=self.usearch_path,
                dtype=self.config.indexing.usearch_dtype,
                embedder=self.embedder,
                load_existing=False,
            )
            usearch_idx.add_chunks(new_chunks)
            self.repository.update_document_index_status(document_id, "indexed")
            total_count = len(usearch_idx.index)
            if job_id is not None:
                self.repository.update_job_stage(
                    job_id=job_id,
                    stage="completed",
                    completed=True,
                )
            return total_count

        # 1. Incremental dense vector update (legacy BM25s + TurboVec)
        all_chunks: list[ChildChunk] | None = None
        dense_idx = DenseIndex.load(
            index_dir=self.dense_index_dir,
            config=self.config.dense_retrieval,
            embedder=self.embedder,
        )
        if dense_idx.is_empty:
            # Fallback to full build if index does not exist yet
            all_chunks = self.repository.get_all_child_chunks()
            dense_idx.build(all_chunks)
        else:
            dense_idx.add_chunks(new_chunks)
        dense_idx.save(self.dense_index_dir)

        # 2. Fast lexical index update (reuse fetched chunks if already queried)
        if all_chunks is None:
            all_chunks = self.repository.get_all_child_chunks()
        lexical_idx = LexicalIndex(config=self.config.lexical_retrieval)
        lexical_idx.build(all_chunks)
        lexical_idx.save(self.bm25_index_dir)

        # 3. Finalize processing job
        if job_id is not None:
            self.repository.update_job_stage(
                job_id=job_id,
                stage="completed",
                completed=True,
            )

        logger.info(
            "Incrementally updated dual search indexes for document",
            document_id=str(document_id),
            new_chunks=len(new_chunks),
            total_chunks=len(all_chunks),
        )
        return len(all_chunks)

    def delete_document_from_indexes(
        self, document_id: UUID, vector_keys: list[int] | None = None
    ) -> int:
        """
        Incrementally remove a deleted document's chunks from Tantivy and USearch (<5ms)
        or fall back to full rebuild for legacy BM25s + TurboVec.
        """
        if self.config.indexing.backend == "tantivy_usearch" and not self.config.raes.enabled:
            tantivy_idx = TantivyLexicalIndex(index_dir=self.tantivy_dir)
            tantivy_idx.delete_document(document_id)
            usearch_idx = USearchDenseIndex(
                config=self.config.dense_retrieval,
                index_path=self.usearch_path,
                dtype=self.config.indexing.usearch_dtype,
                embedder=self.embedder,
                load_existing=False,
            )
            if vector_keys:
                usearch_idx.delete_keys(vector_keys)
            return len(usearch_idx.index)
        return self.reindex_all()

    def sync_after_delete(self) -> int:
        """
        Synchronizes Tantivy/USearch or legacy BM25s/TurboVec indexes after deletion.
        Purges stale chunks so deleted documents cannot be retrieved.
        """
        return self.reindex_all()


def sync_indexes_if_needed(
    pool: Any,
    config: AppConfig | None = None,
    embedder: EmbedderProtocol | None = None,
) -> dict[str, Any]:
    """
    Verify DuckDB child chunks match Tantivy and USearch INT8 artifacts on startup.
    Automatically rebuilds indexes if counts or chunk UUIDs are out of sync.
    """
    import json

    cfg = config if config is not None else load_config()
    backend = "legacy" if cfg.raes.enabled else cfg.indexing.backend
    if backend != "tantivy_usearch":
        return {"synced": True, "reindexed": False, "skipped": True, "reason": "non_tantivy_backend"}

    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT chunk_id FROM chunks")
        db_ids = {str(r[0]) for r in cur.fetchall()}

    tantivy_dir = Path(resolve_repo_path(cfg.indexing.tantivy_dir))
    usearch_path = Path(resolve_repo_path(cfg.indexing.usearch_path))
    keymap_path = usearch_path.with_suffix(".keymap.json")

    tantivy_ready = (tantivy_dir / "meta.json").exists()
    tantivy_count = 0
    if tantivy_ready:
        try:
            tantivy_count = TantivyLexicalIndex(index_dir=tantivy_dir).index.searcher().num_docs
        except Exception as exc:
            logger.warning("Tantivy index check failed; scheduling reindex", error=str(exc))
            tantivy_ready = False

    usearch_ready = usearch_path.exists() and keymap_path.exists()
    keymap_ids: set[str] = set()
    if usearch_ready:
        try:
            raw_map = json.loads(keymap_path.read_text(encoding="utf-8"))
            if isinstance(raw_map, dict):
                keymap_ids = {str(v) for v in raw_map.values()}
            else:
                usearch_ready = False
        except Exception as exc:
            logger.warning("USearch keymap check failed; scheduling reindex", error=str(exc))
            usearch_ready = False

    if db_ids:
        needs_sync = (
            (not tantivy_ready)
            or (not usearch_ready)
            or (tantivy_count != len(db_ids))
            or (keymap_ids != db_ids)
        )
    else:
        needs_sync = (tantivy_count > 0) or (len(keymap_ids) > 0)

    if not needs_sync:
        return {"synced": True, "reindexed": False, "db_chunks": len(db_ids)}

    logger.warning(
        "Detected DuckDB <-> Tantivy/USearch index mismatch; auto-reindexing",
        db_chunks=len(db_ids),
        tantivy_chunks=tantivy_count,
        usearch_chunks=len(keymap_ids),
    )
    repo = RelationalRepository(pool)
    count = ReindexService(repository=repo, config=cfg, embedder=embedder).reindex_all()
    return {
        "synced": True,
        "reindexed": True,
        "db_chunks": count,
        "previous_tantivy": tantivy_count,
        "previous_usearch": len(keymap_ids),
    }
