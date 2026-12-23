"""
Mission B1 — DuckDB Test Isolation & Experimental Infrastructure Hardening Tests.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ragnarok.evals.raes_bench import RaesBenchmarkRunner
from ragnarok.storage.database import (
    DatabasePool,
    assert_safe_db_path,
    is_protected_production_db_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_DBS = [
    REPO_ROOT / "data/ragnarok.duckdb",
    REPO_ROOT / "data/db/ragnarok.duckdb",
    REPO_ROOT / "data/db/ragnarok.duckdb.bak.20261205_103300",
    REPO_ROOT / "data/db/ragnarok.duckdb.bak.20261205_103336",
    REPO_ROOT / "data/experiments/stage_b1_workspace/smoke_test.duckdb",
    REPO_ROOT / "data/experiments/stage_c_calibration.duckdb",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_b1_protected_paths_rejected_in_pytest() -> None:
    """Rejects default and explicit protected production/backup/experiment DuckDB paths."""
    with pytest.raises(PermissionError, match="protected DuckDB path"):
        DatabasePool()

    for p in PROTECTED_DBS:
        assert is_protected_production_db_path(p)
        with pytest.raises(PermissionError, match="protected DuckDB path"):
            DatabasePool(db_path=str(p))
        with pytest.raises(PermissionError, match="protected DuckDB path"):
            assert_safe_db_path(p)


def test_b1_isolated_tmp_path_dbs_are_independent_and_deterministic(
    isolated_db_pool: DatabasePool, tmp_path: Path
) -> None:
    """Verifies isolated tmp_path DBs are independent, deterministic, and leave prod DBs intact."""
    pre_hashes = {p: _sha256(p) for p in PROTECTED_DBS if p.exists()}

    # Query schema tables from fixture pool
    with isolated_db_pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='main' ORDER BY table_name"
        )
        tables_a = [r[0] for r in cur.fetchall()]

    # Create a second independent isolated DB
    db_b = tmp_path / "second_isolated.duckdb"
    schema_path = REPO_ROOT / "scripts" / "init_schema.sql"
    with DatabasePool(db_path=str(db_b)) as pool_b:
        pool_b.init_schema(schema_path)
        with pool_b.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='main' ORDER BY table_name"
            )
            tables_b = [r[0] for r in cur.fetchall()]

    assert tables_a == tables_b
    assert tables_a == [
        "chunks",
        "documents",
        "parent_chunks",
        "processing_jobs",
        "schema_migrations",
    ]
    assert Path(isolated_db_pool.db_path) != db_b

    post_hashes = {p: _sha256(p) for p in PROTECTED_DBS if p.exists()}
    assert post_hashes == pre_hashes


def test_b1_raes_bench_preflight_rejects_unsafe_paths(tmp_path: Path) -> None:
    """Verifies RaesBenchmarkRunner rejects empty or protected DB paths without touching data."""
    with pytest.raises(ValueError, match="non-empty"):
        RaesBenchmarkRunner(db_path="")

    for p in PROTECTED_DBS[:4]:
        with pytest.raises(PermissionError, match="protected"):
            RaesBenchmarkRunner(db_path=str(p), output_dir=tmp_path / "out")

    # Safe explicit tmp_path initialization succeeds without executing EXP-01..EXP-05
    safe_out = tmp_path / "raes_out"
    runner = RaesBenchmarkRunner(
        db_path=str(tmp_path / "bench.duckdb"), output_dir=safe_out, seed=42
    )
    assert runner.output_dir == safe_out
    assert safe_out.is_dir()
