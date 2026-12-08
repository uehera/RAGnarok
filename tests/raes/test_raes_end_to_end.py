"""
End-to-End Integration Tests for Milestone 6 (RAES Pipeline, Telemetry & Real Eval Runner).
"""

from __future__ import annotations

from pathlib import Path

from ragnarok.evals.raes_bench import RaesBenchmarkRunner
from ragnarok.storage.database import DatabasePool


def test_raes_real_pipeline_benchmark_runner_and_snapshot(tmp_path: Path) -> None:
    """Verifies RaesBenchmarkRunner runs real pipeline checks and persists experiment_snapshots."""
    db_file = tmp_path / "raes_eval.duckdb"
    runner = RaesBenchmarkRunner(db_path=str(db_file))
    report = runner.run()

    assert report.total_scenarios == 2
    assert report.passed_scenarios == 2
    assert all(s.passed for s in report.scenarios)

    with (
        DatabasePool(db_path=str(db_file)) as pool,
        pool.connection() as conn,
        conn.cursor() as cur,
    ):
        cur.execute("SELECT benchmark_name FROM experiment_snapshots;")
        rows = cur.fetchall()
        assert len(rows) == 1
        assert rows[0][0] == "raes_real_pipeline_suite"
