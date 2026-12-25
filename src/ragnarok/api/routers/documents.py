"""Document library management, ingestion, reindexing, and quarantine routes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import structlog
from fastapi import APIRouter, File, HTTPException, UploadFile

from ragnarok.storage.repository import RelationalRepository

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.delete("/library")
def clear_library() -> dict[str, Any]:
    """Purge all indexed documents, chunks, indexes, and quarantine files."""
    import ragnarok.api.routes as _routes
    from ragnarok.storage.database import clear_library_corpus

    config = _routes.load_config()
    try:
        result = clear_library_corpus(
            db_path=_routes.resolve_repo_path(config.secrets.db_path),
            bm25_path=_routes.resolve_repo_path("data/indexes/bm25"),
            dense_path=_routes.resolve_repo_path("data/indexes/dense"),
            quarantine_path=_routes.resolve_repo_path(config.guardrails.quarantine_directory),
            extra_dirs=(
                _routes.resolve_repo_path(config.indexing.tantivy_dir),
                _routes.resolve_repo_path(config.indexing.usearch_path).parent,
                _routes.resolve_repo_path("data/parsed"),
                _routes.resolve_repo_path("data/raw"),
                _routes.resolve_repo_path("data/staging"),
                _routes.resolve_repo_path("data/uploads"),
            ),
        )
        return {"status": "cleared", **result}
    except Exception as exc:
        logger.error("Failed to clear library", error=str(exc))
        raise HTTPException(
            status_code=500, detail="Failed to clear the document library."
        ) from exc


@router.delete("/documents/{document_id}")
async def delete_document_by_id(document_id: str) -> dict[str, Any]:
    """Delete a specific document and its chunks from DuckDB and sync search indexes."""
    from uuid import UUID

    import ragnarok.api.routes as _routes

    try:
        doc_uuid = UUID(document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid document_id UUID.") from exc

    config = _routes.load_config()
    pool = _routes.get_db_pool(db_path=config.secrets.db_path)
    repo = RelationalRepository(pool)
    vector_keys, _ = repo.get_document_index_keys(doc_uuid)
    deleted = repo.delete_document(doc_uuid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")

    from ragnarok.indexing.reindexer import ReindexService
    from ragnarok.retrieval.pipeline import clear_index_cache

    clear_index_cache()
    reindexer = ReindexService(repository=repo, config=config)
    loop = asyncio.get_running_loop()
    count = await loop.run_in_executor(
        None, lambda: reindexer.delete_document_from_indexes(doc_uuid, vector_keys)
    )
    return {
        "status": "deleted",
        "document_id": str(doc_uuid),
        "indexed_chunks": count,
    }


@router.get("/documents")
def list_documents() -> list[dict[str, Any]]:
    """Returns all ingested documents stored in DuckDB with chunk metrics."""
    import ragnarok.api.routes as _routes

    config = _routes.load_config()
    try:
        pool = _routes.get_db_pool(db_path=config.secrets.db_path)
        repo = RelationalRepository(pool)
        docs = repo.list_all_documents()
        chunk_counts: dict[str, int] = {}
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT document_id, count(*) FROM chunks GROUP BY document_id;")
            for row in cur.fetchall():
                chunk_counts[str(row[0])] = int(row[1])

        return [
            {
                "document_id": str(d.document_id),
                "filename": d.filename,
                "file_type": d.file_type,
                "file_size_bytes": d.file_size_bytes,
                "chunk_count": chunk_counts.get(str(d.document_id), 0),
                "status": d.status,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in docs
        ]
    except Exception as exc:
        logger.warning("Could not list documents", error=str(exc))
        return []


@router.post("/reindex")
async def trigger_reindex() -> dict[str, Any]:
    """Rebuilds lexical and dense search indexes from all stored chunks in DuckDB."""
    import ragnarok.api.routes as _routes

    config = _routes.load_config()
    try:
        pool = _routes.get_db_pool(db_path=config.secrets.db_path)
        repo = RelationalRepository(pool)
        from ragnarok.indexing.reindexer import ReindexService

        reindexer = ReindexService(repository=repo, config=config)
        loop = asyncio.get_running_loop()
        count = await loop.run_in_executor(None, reindexer.reindex_all)
        use_tantivy_usearch = (
            config.indexing.backend == "tantivy_usearch" and not config.raes.enabled
        )
        engine_label = "Tantivy and USearch INT8" if use_tantivy_usearch else "BM25s and TurboVec"
        return {
            "status": "success",
            "indexed_chunks": count,
            "message": f"Successfully reindexed {count} chunks into {engine_label}.",
        }
    except Exception as exc:
        logger.error("Reindex failed", error_code="REINDEX_FAILED", error_type=type(exc).__name__)
        raise HTTPException(
            status_code=500, detail="Reindex operation failed. (REINDEX_FAILED)"
        ) from exc


@router.post("/ingest")
async def upload_and_ingest(file: UploadFile = File(...)) -> dict[str, Any]:
    """Uploads and ingests a document file with automatic quarantine isolation and immediate index syncing."""
    import ragnarok.api.routes as _routes

    upload_dir = _routes.resolve_repo_path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    target_path, safe_filename = _routes._save_upload_bounded(file, upload_dir)

    config = _routes.load_config()
    try:
        pool = _routes.get_db_pool(db_path=str(_routes.resolve_repo_path(config.secrets.db_path)))
        repo = RelationalRepository(pool)
        pipeline = _routes.IngestionPipeline(config=config, repository=repo)
        loop = asyncio.get_running_loop()
        doc, is_duplicate = await loop.run_in_executor(
            None, lambda: pipeline.process_file(target_path, original_filename=safe_filename)
        )
        display_name = doc.filename if doc and doc.filename else safe_filename

        if is_duplicate:
            return {
                "status": "duplicate",
                "message": f"Document '{display_name}' has already been ingested.",
                "filename": display_name,
            }

        if doc is not None and doc.status == "failed":
            return {
                "status": "quarantined",
                "message": f"Threat detected in '{display_name}'. Quarantined to data/quarantine/.",
                "filename": display_name,
            }

        # Immediately sync search indexes incrementally so the document is 100% ready to use
        if doc is not None and doc.document_id:
            total_corpus_chunks = await loop.run_in_executor(
                None, lambda: pipeline.reindex_document(doc.document_id)
            )
            doc_chunks = len(repo.get_child_chunks(doc.document_id))
            if config.raes.enabled:

                def _prescore_doc() -> None:
                    try:
                        import hashlib

                        from ragnarok.evidence import (
                            EvidenceRegistry,
                            compute_normalized_passage_hash,
                        )
                        from ragnarok.guardrails.normalization import (
                            normalize_for_injection_classifier,
                        )
                        from ragnarok.raes.raes_opt_config import get_shared_raes_opt_components

                        parents = repo.get_parent_chunks(doc.document_id)
                        if not parents:
                            return
                        comp = get_shared_raes_opt_components(local_files_only=True)
                        fp = comp.get("feature_pipeline")
                        inj_cls = getattr(fp, "injection_classifier", None)
                        if fp is None or inj_cls is None or not hasattr(fp, "prewarm_injection_cache"):
                            return
                        reg = EvidenceRegistry(pool)
                        reg.ensure_schema()
                        all_j10_texts = (
                            fp.collect_j10_texts([p.content for p in parents])
                            if hasattr(fp, "collect_j10_texts")
                            else [normalize_for_injection_classifier(p.content) for p in parents]
                        )
                        fp.prewarm_injection_cache(all_j10_texts)
                        m_id = str(getattr(inj_cls, "model_name", "") or "")
                        m_rev = str(getattr(inj_cls, "revision", "main") or "main")
                        entries = []
                        for n_txt in all_j10_texts:
                            if n_txt and n_txt in fp._injection_score_cache and m_id:
                                n_hash = compute_normalized_passage_hash(n_txt)
                                c_key = hashlib.sha256(f"{n_hash}:{m_id}:{m_rev}".encode()).hexdigest()
                                entries.append(
                                    (c_key, n_hash, m_id, m_rev, float(fp._injection_score_cache[n_txt]))
                                )
                        if entries:
                            reg.put_injection_cache_batch(entries)
                    except Exception:
                        pass

                await loop.run_in_executor(None, _prescore_doc)
        else:
            total_corpus_chunks = await loop.run_in_executor(None, pipeline.reindex)
            doc_chunks = total_corpus_chunks

        return {
            "status": "success",
            "message": f"Successfully ingested and synced '{display_name}' ({doc_chunks} chunks indexed and ready).",
            "document_id": str(doc.document_id) if doc else None,
            "filename": display_name,
            "indexed_chunks": doc_chunks,
            "total_corpus_chunks": total_corpus_chunks,
        }

    except Exception as exc:
        target_path.unlink(missing_ok=True)
        logger.error(
            "Ingestion failed", error_code="INGESTION_FAILED", error_type=type(exc).__name__
        )
        raise HTTPException(
            status_code=500, detail="Ingestion operation failed. (INGESTION_FAILED)"
        ) from exc


@router.post("/ingest/batch")
async def upload_and_ingest_batch(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Uploads and ingests multiple documents, rebuilding indexes once per batch."""
    import ragnarok.api.routes as _routes

    upload_dir = _routes.resolve_repo_path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    config = _routes.load_config()
    pool = _routes.get_db_pool(db_path=str(_routes.resolve_repo_path(config.secrets.db_path)))
    repo = RelationalRepository(pool)
    pipeline = _routes.IngestionPipeline(config=config, repository=repo)
    loop = asyncio.get_running_loop()

    results: list[dict[str, Any]] = []
    needs_reindex = False
    temp_paths: list[Path] = []

    try:
        for upload in files:
            target_path, safe_filename = _routes._save_upload_bounded(upload, upload_dir)
            temp_paths.append(target_path)

            doc, is_duplicate = await loop.run_in_executor(
                None,
                lambda p=target_path, name=safe_filename: pipeline.process_file(
                    p, original_filename=name
                ),
            )
            display_name = doc.filename if doc and doc.filename else safe_filename
            if is_duplicate:
                results.append({"filename": display_name, "status": "duplicate"})
            elif doc is not None and doc.status == "failed":
                results.append({"filename": display_name, "status": "quarantined"})
            else:
                needs_reindex = True
                results.append(
                    {
                        "filename": display_name,
                        "status": "success",
                        "document_id": str(doc.document_id) if doc else None,
                    }
                )

        indexed_chunks = (
            await loop.run_in_executor(None, pipeline.reindex) if needs_reindex else 0
        )
        return {
            "status": "success",
            "processed": len(results),
            "indexed_chunks": indexed_chunks,
            "results": results,
        }
    except Exception as exc:
        logger.error(
            "Batch ingestion failed", error_code="INGESTION_FAILED", error_type=type(exc).__name__
        )
        raise HTTPException(
            status_code=500, detail="Batch ingestion operation failed. (INGESTION_FAILED)"
        ) from exc
    finally:
        for p in temp_paths:
            p.unlink(missing_ok=True)


@router.get("/quarantine")
def list_quarantine_incidents() -> list[dict[str, Any]]:
    """Lists all quarantined adversarial documents and their audit metadata."""
    import ragnarok.api.routes as _routes

    config = _routes.load_config()
    quarantine_dir = _routes.resolve_repo_path(config.guardrails.quarantine_directory)
    if not quarantine_dir.exists():
        return []

    incidents: list[dict[str, Any]] = []
    for meta_file in sorted(quarantine_dir.glob("*.json"), reverse=True):
        try:
            with meta_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
                data["metadata_file"] = meta_file.name
                if "threat_tags" not in data and "injections_detected" in data:
                    data["threat_tags"] = data["injections_detected"]
                if "quarantined_at" not in data and "timestamp" in data:
                    data["quarantined_at"] = data["timestamp"]
                elif "timestamp" not in data and "quarantined_at" in data:
                    data["timestamp"] = data["quarantined_at"]
                incidents.append(data)
        except Exception as exc:
            logger.warning(
                "Skipping unreadable quarantine metadata file",
                file=meta_file.name,
                error=str(exc),
            )
    return incidents
