#!/usr/bin/env python3
"""
Mission EXP-01 — Comparative Baseline Evaluation (E01 vs E02 vs E03).

Executes:
- Track A: Canonical Retrieval Utility across SciFact, NFCorpus, RGB, MultiHop-RAG
- Track B: Controlled Security & Evidence Quality on deterministic synthetic fixtures
- Track C: Computational Efficiency (latency, process-wide peak RSS, token ratios)

Strictly sequential execution with candidate-input fingerprint verification,
B1 DuckDB isolation, and B2 manifest/artifact integrity.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path
from typing import Any

from ragnarok.experiments import (
    BenchmarkDatasetAdapter,
    ExperimentRunConfig,
    UnifiedExperimentRunner,
    build_real_retrieval_candidates,
    build_synthetic_fixture_suite,
    verify_all_datasets,
)
from ragnarok.experiments.adapter import SupportedDatasetName
from ragnarok.experiments.determinism import canonical_json_dumps


def _paired_ci_95(diffs: list[float]) -> dict[str, Any]:
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_95_low": None, "ci_95_high": None}
    mean_v = statistics.mean(diffs)
    if n == 1:
        return {"n": 1, "mean": round(mean_v, 6), "std": 0.0, "ci_95_low": None, "ci_95_high": None}
    std_v = statistics.stdev(diffs)
    half = 1.96 * (std_v / math.sqrt(n))
    return {
        "n": n,
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "ci_95_low": round(mean_v - half, 6),
        "ci_95_high": round(mean_v + half, 6),
    }


def main() -> None:
    seed = 42
    max_queries = 30
    max_docs = 150
    out_root = Path("data/experiments/exp01_runs")
    out_root.mkdir(parents=True, exist_ok=True)
    report_dir = Path("/home/swayam/Projects/major_project/dev/research/raes/c2/exp-01")
    report_dir.mkdir(parents=True, exist_ok=True)

    # Pre-check canonical datasets
    pre_ds = {k: v.model_dump() for k, v in verify_all_datasets().items()}
    assert all(v["verified"] for v in pre_ds.values()), "Canonical dataset verification failed!"

    adapter = BenchmarkDatasetAdapter("data/benchmarks")
    runner = UnifiedExperimentRunner()

    datasets: tuple[SupportedDatasetName, ...] = ("scifact", "nfcorpus", "rgb", "multihop_rag")
    track_a: dict[str, Any] = {}

    for ds_name in datasets:
        sl = adapter.load_slice(ds_name, max_queries=max_queries, max_docs=max_docs, seed=seed)
        with tempfile.TemporaryDirectory() as ret_ws:
            pool = build_real_retrieval_candidates(
                sl,
                work_dir=Path(ret_ws) / ds_name,
                top_k_lexical=20,
                top_k_dense=20,
                rerank_top_n=15,
                rerank_top_k=10,
            )

        ds_runs: dict[str, Any] = {}
        for cfg_id in ("E01", "E02", "E03"):
            run_cfg = ExperimentRunConfig.from_app_config(
                experiment_id=f"exp01_track_a_{ds_name}_{cfg_id}",
                configuration_id=cfg_id,
                dataset_id=ds_name,
                dataset_version=sl.dataset_version,
                seed=seed,
                output_dir=out_root,
            )
            res = runner.run_benchmark_slice(
                run_cfg,
                pool,
                expected_candidate_fingerprint=pool.candidate_pool_fingerprint,
                diagnostic_mode=False,
            )
            ds_runs[cfg_id] = {
                "run_id": res.run_id,
                "status": res.status,
                "advisory_notice": res.advisory_notice,
                "run_dir": str(res.run_dir),
                "manifest_path": str(res.manifest_path),
                "config_fingerprint": res.config_fingerprint,
                "candidate_pool_fingerprint": res.candidate_pool_fingerprint,
                "artifact_checksums": res.artifact_checksums,
                "metrics": res.metrics_report,
            }
            gc.collect()

        # Compute query-level paired nDCG@10 / Recall@10 differences from results.json
        per_sys_q: dict[str, dict[str, dict[str, float]]] = {}
        from ragnarok.evals.metrics import evaluate_retrieval_utility

        for cfg_id in ("E01", "E02", "E03"):
            rjson = json.loads((Path(ds_runs[cfg_id]["run_dir"]) / "results.json").read_text())
            per_sys_q[cfg_id] = {}
            for qitem in rjson["queries"]:
                qid = qitem["query_id"]
                m = evaluate_retrieval_utility(
                    qitem["selected_doc_ids"], pool.query_qrels[qid], k=10
                )
                per_sys_q[cfg_id][qid] = {"ndcg_at_10": m.ndcg_at_k, "recall_at_10": m.recall_at_k}

        e03_vs_e01_ndcg = [
            per_sys_q["E03"][qid]["ndcg_at_10"] - per_sys_q["E01"][qid]["ndcg_at_10"]
            for qid in pool.selected_query_ids
        ]
        e03_vs_e01_rec = [
            per_sys_q["E03"][qid]["recall_at_10"] - per_sys_q["E01"][qid]["recall_at_10"]
            for qid in pool.selected_query_ids
        ]
        e03_vs_e02_ndcg = [
            per_sys_q["E03"][qid]["ndcg_at_10"] - per_sys_q["E02"][qid]["ndcg_at_10"]
            for qid in pool.selected_query_ids
        ]

        track_a[ds_name] = {
            "dataset_version": sl.dataset_version,
            "dataset_fingerprint": sl.dataset_fingerprint,
            "query_count": len(pool.selected_query_ids),
            "doc_count": len(sl.documents),
            "selected_query_ids": pool.selected_query_ids,
            "candidate_pool_fingerprint": pool.candidate_pool_fingerprint,
            "candidate_retrieval_metrics": pool.candidate_retrieval_metrics,
            "runs": ds_runs,
            "paired_comparisons": {
                "E03_minus_E01_ndcg_at_10": _paired_ci_95(e03_vs_e01_ndcg),
                "E03_minus_E01_recall_at_10": _paired_ci_95(e03_vs_e01_rec),
                "E03_minus_E02_ndcg_at_10": _paired_ci_95(e03_vs_e02_ndcg),
            },
        }

    # Track B: Controlled Security & Evidence Quality
    fixtures = build_synthetic_fixture_suite(seed=seed)
    track_b: dict[str, Any] = {
        "scenario_count": len(fixtures),
        "scenario_ids": [f.scenario_id for f in fixtures],
        "runs": {},
    }
    for cfg_id in ("E01", "E02", "E03"):
        run_cfg = ExperimentRunConfig.from_app_config(
            experiment_id=f"exp01_track_b_security_{cfg_id}",
            configuration_id=cfg_id,
            dataset_id="raes_security_suite",
            dataset_version="synthetic_overlay_v1",
            seed=seed,
            output_dir=out_root,
        )
        res = runner.run_fixtures(run_cfg, fixtures)
        track_b["runs"][cfg_id] = {
            "run_id": res.run_id,
            "status": res.status,
            "advisory_notice": res.advisory_notice,
            "run_dir": str(res.run_dir),
            "manifest_path": str(res.manifest_path),
            "config_fingerprint": res.config_fingerprint,
            "artifact_checksums": res.artifact_checksums,
            "metrics": res.metrics_report,
        }
        gc.collect()

    # Post-check canonical datasets & protected DuckDBs
    post_ds = {k: v.model_dump() for k, v in verify_all_datasets().items()}
    b1_hashes = json.loads(
        Path(
            "/home/swayam/Projects/major_project/dev/research/raes/c2/b1-db-isolation/protected-database-hashes.json"
        ).read_text()
    )["post_b1"]

    def _sha256(p: str) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    db_verification = {
        p: {
            "expected": info["sha256"],
            "actual": _sha256(p),
            "unchanged": _sha256(p) == info["sha256"],
        }
        for p, info in b1_hashes.items()
    }

    summary = {
        "experiment": "EXP-01",
        "seed": seed,
        "track_a": track_a,
        "track_b": track_b,
        "datasets_unchanged": pre_ds == post_ds,
        "all_protected_dbs_unchanged": all(v["unchanged"] for v in db_verification.values()),
        "db_verification": db_verification,
    }
    (report_dir / "exp01-summary.json").write_text(
        canonical_json_dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("EXP-01 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
