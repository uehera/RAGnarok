"""
DuckDB Embedded Storage Infrastructure.

Provides connection management, schema initialization, and health diagnostics
using embedded DuckDB with strict resource management and thread safety.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import duckdb


class DuckDBCursorWrapper:
    """
    Wrapper around DuckDB connection maintaining DBAPI cursor compatibility
    on the exact same connection to preserve transaction boundaries.
    """

    def __init__(self, conn: duckdb.DuckDBPyConnection, lock: threading.RLock) -> None:
        self._conn = conn
        self._lock = lock
        self._res: duckdb.DuckDBPyConnection | None = None

    def execute(self, query: Any, parameters: Any = None) -> DuckDBCursorWrapper:
        with self._lock:
            q_str = query.as_string(None) if hasattr(query, "as_string") else str(query)
            clean_query = q_str.replace("%s", "?")
            if parameters is not None:
                self._res = self._conn.execute(clean_query, parameters)
            else:
                self._res = self._conn.execute(clean_query)
            return self

    def executemany(self, query: Any, seq_of_parameters: Any) -> DuckDBCursorWrapper:
        """Executes a parameterized query across a sequence of parameter tuples."""
        with self._lock:
            q_str = query.as_string(None) if hasattr(query, "as_string") else str(query)
            clean_query = q_str.replace("%s", "?")
            self._res = self._conn.executemany(clean_query, seq_of_parameters)
            return self

    def fetchone(self) -> Any:
        with self._lock:
            if self._res is not None:
                return self._res.fetchone()
            return self._conn.fetchone()

    def fetchall(self) -> list[Any]:
        with self._lock:
            if self._res is not None:
                return self._res.fetchall()
            return self._conn.fetchall()

    @property
    def rowcount(self) -> int:
        return self._conn.rowcount

    def close(self) -> None:
        pass


class DuckDBConnectionWrapper:
    """Wrapper around DuckDB connection providing context-managed transactions."""

    def __init__(self, conn: duckdb.DuckDBPyConnection, lock: threading.RLock) -> None:
        self._conn = conn
        self._lock = lock

    @contextmanager
    def transaction(self) -> Generator[DuckDBConnectionWrapper, None, None]:
        with self._lock:
            self._conn.execute("BEGIN TRANSACTION;")
            try:
                yield self
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    @contextmanager
    def cursor(self) -> Generator[DuckDBCursorWrapper, None, None]:
        with self._lock:
            wrapper = DuckDBCursorWrapper(self._conn, self._lock)
            try:
                yield wrapper
            finally:
                wrapper.close()

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._conn.execute(*args, **kwargs)

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def close(self) -> None:
        pass


_REPO_ROOT = Path(__file__).resolve().parents[3]


def is_protected_production_db_path(db_path: str | Path) -> bool:
    """Return True if db_path targets a protected production, backup, or experiment DuckDB file."""
    raw = str(db_path)
    if raw == ":memory:":
        return False
    resolved = Path(raw).expanduser().resolve()
    if resolved.name.startswith("ragnarok.duckdb") and resolved.parent in {
        (_REPO_ROOT / "data").resolve(),
        (_REPO_ROOT / "data" / "db").resolve(),
    }:
        return True
    exp_dir = (_REPO_ROOT / "data" / "experiments").resolve()
    return resolved.parent == exp_dir or exp_dir in resolved.parents


def assert_safe_db_path(db_path: str | Path, allow_prod_db: bool = False) -> None:
    """Reject protected production/experiment DB paths when isolation is enforced."""
    if allow_prod_db:
        return
    in_isolated_mode = (
        os.environ.get("RAGNAROK_FORBID_PROD_DB") == "1" or "PYTEST_CURRENT_TEST" in os.environ
    )
    if in_isolated_mode and is_protected_production_db_path(db_path):
        raise PermissionError(
            f"Refusing to open protected DuckDB path in isolated/test mode: {db_path}"
        )


class DatabasePool:
    """
    Stateful service managing DuckDB connection lifecycle.
    Encapsulates connection parameters and provides safe context-managed sessions.
    """

    def __init__(
        self,
        database_url: str = "data/db/ragnarok.duckdb",
        min_connections: int = 1,
        max_connections: int = 10,
        timeout_seconds: float = 30.0,
        db_path: str | Path | None = None,
        allow_prod_db: bool = False,
    ) -> None:
        raw = str(db_path or database_url)
        if raw.startswith("postgresql://") or raw.startswith("postgres://"):
            self.db_path = "data/db/ragnarok.duckdb"
        else:
            self.db_path = raw

        assert_safe_db_path(self.db_path, allow_prod_db=allow_prod_db)

        self.database_url = self.db_path
        self.min_connections = min_connections
        self.max_connections = max_connections
        self.timeout_seconds = timeout_seconds
        self._is_closed: bool = False
        self._lock = threading.RLock()
        self._conn: duckdb.DuckDBPyConnection | None = None

    @property
    def is_closed(self) -> bool:
        """Returns True if the connection pool has been closed."""
        return self._is_closed

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            if self._conn is None:
                if self.db_path != ":memory:":
                    Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
                self._conn = duckdb.connect(self.db_path)
            return self._conn

    @contextmanager
    def connection(self) -> Generator[DuckDBConnectionWrapper, None, None]:
        """
        Context manager yielding an active connection wrapper.
        Ensures thread-safe access and resource cleanup.
        """
        if self._is_closed:
            raise RuntimeError("DatabasePool is closed")

        raw_conn = self._get_connection()
        wrapper = DuckDBConnectionWrapper(raw_conn, self._lock)
        yield wrapper

    def health_check(self) -> bool:
        """
        Verifies DuckDB storage and checks that all 4 required metadata tables exist.
        """
        try:
            with self.connection() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1;")
                row = cur.fetchone()
                if not row or row[0] != 1:
                    return False

                cur.execute(
                    """
                    SELECT table_name FROM information_schema.tables
                    WHERE table_name IN ('documents', 'parent_chunks', 'chunks', 'processing_jobs');
                    """
                )
                tables = [r[0] for r in cur.fetchall()]
                return len(tables) == 4
        except Exception:
            return False

    def init_schema(self, schema_sql_path: Path | str) -> None:
        """
        Applies SQL DDL to initialize schema tables, unique constraints, and indexes.
        """
        path = Path(schema_sql_path)
        if not path.exists():
            raise FileNotFoundError(f"Schema file not found at: {path}")

        sql_content = path.read_text(encoding="utf-8")
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(sql_content)

    def checkpoint(self) -> None:
        """Flushes WAL and compacts DuckDB storage safely."""
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute("CHECKPOINT;")

    def close(self) -> None:
        """Closes the connection manager."""
        with self._lock:
            if self._conn is not None:
                with suppress(Exception):
                    self._conn.close()
                self._conn = None
            self._is_closed = True

    def __enter__(self) -> DatabasePool:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()


_POOL_REGISTRY: dict[str, DatabasePool] = {}
_POOL_REGISTRY_LOCK = threading.RLock()


def get_db_pool(db_path: str = "data/db/ragnarok.duckdb") -> DatabasePool:
    """Returns a shared, thread-safe DatabasePool instance for the given DuckDB path."""
    if db_path.startswith("postgresql://") or db_path.startswith("postgres://"):
        normalized = "data/db/ragnarok.duckdb"
    else:
        normalized = db_path

    if normalized == ":memory:":
        canonical = ":memory:"
    else:
        path_obj = Path(normalized).expanduser()
        if not path_obj.is_absolute():
            path_obj = _REPO_ROOT / path_obj
        canonical = str(path_obj.resolve())
    assert_safe_db_path(canonical)
    with _POOL_REGISTRY_LOCK:
        pool = _POOL_REGISTRY.get(canonical)
        if pool is None or pool.is_closed:
            pool = DatabasePool(db_path=canonical)
            _POOL_REGISTRY[canonical] = pool
        return pool


def close_all_pools() -> None:
    """Closes all registered DatabasePool instances cleanly on process shutdown."""
    with _POOL_REGISTRY_LOCK:
        for pool in _POOL_REGISTRY.values():
            pool.close()
        _POOL_REGISTRY.clear()


def _check_bm25_index_health(bm25_path: Path) -> tuple[bool, str]:
    """Verify BM25s index usability from manifest and persisted index artifacts."""
    import json

    tantivy_meta = bm25_path.parent / "tantivy" / "meta.json"
    if tantivy_meta.exists():
        return True, "ready"
    if not bm25_path.exists():
        return False, "missing"
    manifest_file = bm25_path / "manifest.json"
    if manifest_file.exists():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            return False, "invalid_manifest"
        if not isinstance(manifest, dict) or manifest.get("backend") != "bm25s":
            return False, "invalid_manifest"
        chunk_cnt = manifest.get("chunk_count")
        if not isinstance(chunk_cnt, int) or chunk_cnt < 0:
            return False, "invalid_manifest"
        if chunk_cnt == 0:
            return False, "empty"
        ids_file = bm25_path / "chunk_ids.json"
        if not ids_file.exists():
            return False, "incomplete_artifacts"
        try:
            ids = json.loads(ids_file.read_text(encoding="utf-8"))
            if not isinstance(ids, list) or len(ids) != chunk_cnt:
                return False, "count_mismatch"
        except Exception:
            return False, "corrupt_chunk_ids"
        if not (bm25_path / "params.index.json").exists():
            return False, "incomplete_artifacts"
        return True, "ready"

    # Legacy fallback without manifest: require both chunk_ids.json and params.index.json
    if (bm25_path / "chunk_ids.json").exists() and (bm25_path / "params.index.json").exists():
        return True, "ready"
    return False, "not_initialized"


def _check_dense_index_health(dense_path: Path) -> tuple[bool, str]:
    """Verify TurboVec dense index usability from manifest, index.tvim, and id_map.json."""
    import json

    usearch_vec = dense_path.parent / "usearch" / "vectors.usearch"
    usearch_map = dense_path.parent / "usearch" / "vectors.keymap.json"
    if usearch_vec.exists() and usearch_map.exists():
        return True, "ready"
    if not dense_path.exists():
        return False, "missing"
    index_file = dense_path / "index.tvim"
    id_map_file = dense_path / "id_map.json"
    manifest_file = dense_path / "manifest.json"

    if manifest_file.exists():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            return False, "invalid_manifest"
        if not isinstance(manifest, dict) or manifest.get("backend") != "turbovec":
            return False, "invalid_manifest"
        vec_cnt = manifest.get("vector_count")
        if not isinstance(vec_cnt, int) or vec_cnt < 0:
            return False, "invalid_manifest"
        if vec_cnt == 0:
            return False, "empty"

    if not index_file.exists() or not id_map_file.exists():
        return False, "incomplete_artifacts"
    if index_file.stat().st_size == 0:
        return False, "empty_index_file"
    try:
        id_map = json.loads(id_map_file.read_text(encoding="utf-8"))
        if not isinstance(id_map, (list, dict)):
            return False, "corrupt_id_map"
        if isinstance(id_map, list) and len(id_map) == 0:
            return False, "empty"
        if isinstance(id_map, dict) and len(id_map) == 0:
            return False, "empty"
    except Exception:
        return False, "corrupt_id_map"
    return True, "ready"


def inspect_corpus_and_index_health(
    *,
    db_path: str | Path,
    bm25_path: Path,
    dense_path: Path,
    quarantine_path: Path,
) -> dict[str, Any]:
    """
    Inspect DuckDB corpus health and BM25/Dense index readiness without creating missing DB files
    or representing unavailable counts as zero.
    """
    quarantine_count = (
        len(list(quarantine_path.glob("*.json"))) if quarantine_path.exists() else 0
    )
    bm25_ready, bm25_detail = _check_bm25_index_health(bm25_path)
    dense_ready, dense_detail = _check_dense_index_health(dense_path)

    raw_db = str(db_path)
    is_memory = raw_db == ":memory:"
    resolved_db_path = Path(raw_db) if is_memory else Path(raw_db).expanduser()
    if not is_memory and not resolved_db_path.is_absolute():
        resolved_db_path = (_REPO_ROOT / resolved_db_path).resolve()

    db_size_bytes: int | None = (
        resolved_db_path.stat().st_size
        if (not is_memory and resolved_db_path.exists())
        else None
    )

    doc_count: int | None = None
    parent_count: int | None = None
    chunk_count: int | None = None
    jobs_completed: int | None = None
    jobs_failed: int | None = None
    db_status = "unavailable"
    db_error: str | None = None
    db_lock_warning: str | None = None

    try:
        assert_safe_db_path(resolved_db_path if not is_memory else ":memory:")
    except PermissionError:
        db_status = "isolated_blocked"
        db_error = "Protected database path blocked in isolated/test mode."
        return {
            "db_status": db_status,
            "db_error": db_error,
            "db_lock_warning": None,
            "db_size_bytes": db_size_bytes,
            "document_count": None,
            "parent_chunk_count": None,
            "child_chunk_count": None,
            "jobs_completed": None,
            "jobs_failed": None,
            "quarantine_count": quarantine_count,
            "bm25_index_ready": bm25_ready,
            "bm25_index_detail": bm25_detail,
            "dense_index_ready": dense_ready,
            "dense_index_detail": dense_detail,
            "corpus_ready": False,
        }

    if not is_memory and not resolved_db_path.exists():
        return {
            "db_status": "missing",
            "db_error": "Database file does not exist.",
            "db_lock_warning": None,
            "db_size_bytes": None,
            "document_count": None,
            "parent_chunk_count": None,
            "child_chunk_count": None,
            "jobs_completed": None,
            "jobs_failed": None,
            "quarantine_count": quarantine_count,
            "bm25_index_ready": bm25_ready,
            "bm25_index_detail": bm25_detail,
            "dense_index_ready": dense_ready,
            "dense_index_detail": dense_detail,
            "corpus_ready": False,
        }

    try:
        pool = get_db_pool(db_path=str(resolved_db_path) if not is_memory else ":memory:")
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_name IN ('documents', 'parent_chunks', 'chunks', 'processing_jobs');
                """
            )
            found_tables = {r[0] for r in cur.fetchall()}
            required_tables = {"documents", "parent_chunks", "chunks", "processing_jobs"}
            if found_tables != required_tables:
                missing = sorted(required_tables - found_tables)
                return {
                    "db_status": "invalid_schema",
                    "db_error": f"Missing required schema tables: {', '.join(missing)}",
                    "db_lock_warning": None,
                    "db_size_bytes": db_size_bytes,
                    "document_count": None,
                    "parent_chunk_count": None,
                    "child_chunk_count": None,
                    "jobs_completed": None,
                    "jobs_failed": None,
                    "quarantine_count": quarantine_count,
                    "bm25_index_ready": bm25_ready,
                    "bm25_index_detail": bm25_detail,
                    "dense_index_ready": dense_ready,
                    "dense_index_detail": dense_detail,
                    "corpus_ready": False,
                }

            cur.execute("SELECT count(*) FROM documents;")
            doc_count = int((cur.fetchone() or [0])[0])
            cur.execute("SELECT count(*) FROM parent_chunks;")
            parent_count = int((cur.fetchone() or [0])[0])
            cur.execute("SELECT count(*) FROM chunks;")
            chunk_count = int((cur.fetchone() or [0])[0])
            cur.execute("SELECT count(*) FROM processing_jobs WHERE stage = 'completed';")
            jobs_completed = int((cur.fetchone() or [0])[0])
            cur.execute("SELECT count(*) FROM processing_jobs WHERE stage = 'failed';")
            jobs_failed = int((cur.fetchone() or [0])[0])
            db_status = "online"
    except Exception as exc:
        err_text = str(exc)
        err_lower = err_text.lower()
        if "conflicting lock" in err_lower or "lock" in err_lower:
            db_status = "locked"
            db_lock_warning = "Database locked by another RAGnarok process (e.g., rag ui)."
            db_error = db_lock_warning
        elif "catalog error" in err_lower or "does not exist" in err_lower:
            db_status = "invalid_schema"
            db_error = "Database schema is invalid or incomplete."
        else:
            db_status = "unavailable"
            db_error = "Database inspection failed."

    corpus_ready = bool(
        db_status == "online"
        and (chunk_count == 0 or (bm25_ready and dense_ready))
    )
    return {
        "db_status": db_status,
        "db_error": db_error,
        "db_lock_warning": db_lock_warning,
        "db_size_bytes": db_size_bytes,
        "document_count": doc_count,
        "parent_chunk_count": parent_count,
        "child_chunk_count": chunk_count,
        "jobs_completed": jobs_completed,
        "jobs_failed": jobs_failed,
        "quarantine_count": quarantine_count,
        "bm25_index_ready": bm25_ready,
        "bm25_index_detail": bm25_detail,
        "dense_index_ready": dense_ready,
        "dense_index_detail": dense_detail,
        "corpus_ready": corpus_ready,
    }


def clear_library_corpus(
    *,
    db_path: str | Path,
    bm25_path: str | Path,
    dense_path: str | Path,
    quarantine_path: str | Path,
    extra_dirs: tuple[str | Path, ...] = (),
) -> dict[str, int]:
    """
    Purge all indexed documents, chunks, jobs, evidence ledger rows, indexes,
    and quarantine/staging artifacts while preserving the DuckDB schema.
    """
    import shutil

    pool = get_db_pool(str(db_path))
    deleted_docs = 0
    deleted_chunks = 0
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            )
            existing_tables = {row[0] for row in cur.fetchall()}

            if "documents" in existing_tables:
                cur.execute("SELECT COUNT(*) FROM documents")
                deleted_docs = int(cur.fetchone()[0] or 0)
            if "chunks" in existing_tables:
                cur.execute("SELECT COUNT(*) FROM chunks")
                deleted_chunks = int(cur.fetchone()[0] or 0)

            for table in (
                "chunks",
                "parent_chunks",
                "processing_jobs",
                "documents",
                "evidence_items",
                "evidence_bundles",
                "raes_decisions",
                "evidence_records",
            ):
                if table in existing_tables:
                    cur.execute(f"DELETE FROM {table}")
            with suppress(Exception):
                cur.execute("CHECKPOINT")

    cleared_files = 0
    for target_dir in (bm25_path, dense_path, quarantine_path, *extra_dirs):
        p = Path(target_dir)
        if not p.exists():
            continue
        for child in p.iterdir():
            if child.name == ".gitkeep":
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
            cleared_files += 1

    with suppress(Exception):
        from ragnarok.retrieval.pipeline import clear_index_cache

        clear_index_cache()

    return {
        "deleted_documents": deleted_docs,
        "deleted_chunks": deleted_chunks,
        "cleared_artifacts": cleared_files,
    }
