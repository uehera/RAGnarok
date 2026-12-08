#!/usr/bin/env python3
"""
Mission EXP-02 — PRA Ablation Study (Full RAES vs RAES Without PRA).

Executes Condition A (Full RAES, E03) and Condition B (RAES w/o PRA,
RaesAblationConfig(enable_pra=False)) sequentially across:
- Track A: SciFact, NFCorpus, RGB, MultiHop-RAG (30 queries / 150 docs, seed=42)
- Track B: Deterministic synthetic provenance & security fixtures (seed=42)
- Track C: Computational efficiency & PRA latency profiling
"""

from __future__ import annotations

import gc
import json
import math
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from ragnarok.evals.metrics import evaluate_retrieval_utility
from ragnarok.evidence import EvidenceRegistry
from ragnarok.experiments import (
    ArtifactManager,
    BenchmarkDatasetAdapter,
    ExperimentRunConfig,
    UnifiedExperimentRunner,
    build_real_retrieval_candidates,
    build_synthetic_fixture_suite,
    verify_all_datasets,
)
from ragnarok.experiments.adapter import SupportedDatasetName
from ragnarok.experiments.determinism import canonical_json_dumps
from ragnarok.experiments.manifest import sha256_file
from ragnarok.raes import RaesAblationConfig, RaesPipeline
from ragnarok.storage.database import DatabasePool


def _paired_bootstrap_ci_95(
    diffs: list[float], *, seed: int = 42, n_boot: int = 10000
) -> dict[str, Any]:
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_95_low": None, "ci_95_high": None}
    mean_v = statistics.mean(diffs)
    std_v = statistics.stdev(diffs) if n > 1 else 0.0
    rng = random.Random(seed)
    boot_means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "n": n,
        "seed": seed,
        "n_boot": n_boot,
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "norm_ci_95_low": round(mean_v - 1.96 * (std_v / math.sqrt(n)), 6) if n > 1 else None,
        "norm_ci_95_high": round(mean_v + 1.96 * (std_v / math.sqrt(n)), 6) if n > 1 else None,
        "boot_ci_95_low": round(boot_means[int(0.025 * n_boot)], 6),
        "boot_ci_95_high": round(boot_means[min(n_boot - 1, int(0.975 * n_boot))], 6),
    }


def _hash_tree(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {str(p): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def main() -> None:
    seed = 42
    max_queries = 30
    max_docs = 150
    out_root = Path("data/experiments/exp02_runs")
    out_root.mkdir(parents=True, exist_ok=True)

    # Pre-run integrity baseline
    pre_ds = {k: v.model_dump() for k, v in verify_all_datasets().items()}
    assert all(v["verified"] for v in pre_ds.values()), "Canonical dataset verification failed!"
    pre_exp01_runs = _hash_tree(Path("data/experiments/exp01_runs"))
    pre_exp01_audit = _hash_tree(Path("data/experiments/exp01_audit"))
    pre_exp01_2 = _hash_tree(Path("data/experiments/exp01_2_remediation"))
    b1_hashes = json.loads(
        Path(
            "/home/swayam/Projects/major_project/dev/research/raes/c2/b1-db-isolation/protected-database-hashes.json"
        ).read_text()
    )["post_b1"]

    adapter = BenchmarkDatasetAdapter("data/benchmarks")
    runner = UnifiedExperimentRunner()

    conditions: dict[str, RaesAblationConfig] = {
        "Full_RAES": RaesAblationConfig(enable_pra=True),
        "RAES_no_PRA": RaesAblationConfig(enable_pra=False),
    }

    # Track A: Canonical Retrieval Utility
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

        cond_runs: dict[str, Any] = {}
        per_cond_q: dict[str, dict[str, dict[str, float]]] = {}

        for cond_name, abl_cfg in conditions.items():
            run_cfg = ExperimentRunConfig.from_app_config(
                experiment_id=f"exp02_track_a_{ds_name}_{cond_name}",
                configuration_id="E03",
                dataset_id=ds_name,
                dataset_version=sl.dataset_version,
                seed=seed,
                output_dir=out_root,
            )
            res = runner.run_benchmark_slice(
                run_cfg,
                pool,
                expected_candidate_fingerprint=pool.candidate_pool_fingerprint,
                ablation_override=abl_cfg,
                diagnostic_mode=False,
            )
            man_data = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            ok_chk, chk_errs = ArtifactManager.verify_artifacts(
                res.run_dir, man_data["artifact_checksums"]
            )
            assert ok_chk, f"Artifact checksum verification failed for {res.run_dir}: {chk_errs}"

            rjson = json.loads((res.run_dir / "results.json").read_text(encoding="utf-8"))
            per_cond_q[cond_name] = {}
            for qitem in rjson["queries"]:
                qid = qitem["query_id"]
                m = evaluate_retrieval_utility(
                    qitem["selected_doc_ids"], pool.query_qrels[qid], k=10
                )
                per_cond_q[cond_name][qid] = {
                    "ndcg_at_10": m.ndcg_at_k,
                    "recall_at_10": m.recall_at_k,
                }

            cond_runs[cond_name] = {
                "run_id": res.run_id,
                "status": res.status,
                "run_dir": str(res.run_dir),
                "manifest_path": str(res.manifest_path),
                "config_fingerprint": res.config_fingerprint,
                "candidate_pool_fingerprint": res.candidate_pool_fingerprint,
                "ablation_config": res.ablation_config,
                "checksums_verified": ok_chk,
                "metrics": res.metrics_report,
            }
            gc.collect()

        ndcg_diffs = [
            per_cond_q["Full_RAES"][qid]["ndcg_at_10"]
            - per_cond_q["RAES_no_PRA"][qid]["ndcg_at_10"]
            for qid in pool.selected_query_ids
        ]
        rec_diffs = [
            per_cond_q["Full_RAES"][qid]["recall_at_10"]
            - per_cond_q["RAES_no_PRA"][qid]["recall_at_10"]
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
            "conditions": cond_runs,
            "paired_comparisons": {
                "Full_RAES_minus_RAES_no_PRA_ndcg_at_10": _paired_bootstrap_ci_95(
                    ndcg_diffs, seed=seed
                ),
                "Full_RAES_minus_RAES_no_PRA_recall_at_10": _paired_bootstrap_ci_95(
                    rec_diffs, seed=seed
                ),
            },
        }

    # Track B: Provenance & Security Evaluation + PRA-Specific Decision Traces
    fixtures = build_synthetic_fixture_suite(seed=seed)
    track_b: dict[str, Any] = {
        "scenario_count": len(fixtures),
        "scenario_ids": [f.scenario_id for f in fixtures],
        "fixture_fingerprints": {f.scenario_id: f.fixture_fingerprint for f in fixtures},
        "conditions": {},
    }
    for cond_name, abl_cfg in conditions.items():
        run_cfg = ExperimentRunConfig.from_app_config(
            experiment_id=f"exp02_track_b_provenance_{cond_name}",
            configuration_id="E03",
            dataset_id="raes_security_suite",
            dataset_version="synthetic_overlay_v1",
            seed=seed,
            output_dir=out_root,
        )
        res = runner.run_fixtures(run_cfg, fixtures, ablation_override=abl_cfg)
        man_data = json.loads(res.manifest_path.read_text(encoding="utf-8"))
        ok_chk, chk_errs = ArtifactManager.verify_artifacts(
            res.run_dir, man_data["artifact_checksums"]
        )
        assert ok_chk, f"Artifact checksum verification failed for {res.run_dir}: {chk_errs}"
        track_b["conditions"][cond_name] = {
            "run_id": res.run_id,
            "status": res.status,
            "run_dir": str(res.run_dir),
            "manifest_path": str(res.manifest_path),
            "ablation_config": res.ablation_config,
            "checksums_verified": ok_chk,
            "metrics": res.metrics_report,
        }
        gc.collect()

    # PRA-specific item-level decision traces & PRA execution latency on Track B
    pra_traces: list[dict[str, Any]] = []
    pra_latencies_ms: list[float] = []
    with DatabasePool(":memory:") as pool:
        pool.init_schema("scripts/init_schema.sql")
        UnifiedExperimentRunner._register_fixtures(pool, fixtures)
        reg = EvidenceRegistry(pool)
        raes_full = RaesPipeline(registry=reg, ablation_config=conditions["Full_RAES"])
        raes_nopra = RaesPipeline(registry=reg, ablation_config=conditions["RAES_no_PRA"])

        # Wrap pra.assess to measure PRA execution latency accurately
        orig_pra_assess = raes_full.pra.assess

        def _timed_pra_assess(features: Any) -> Any:
            t0 = time.perf_counter()
            out = orig_pra_assess(features)
            pra_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return out

        raes_full.pra.assess = _timed_pra_assess  # type: ignore[method-assign]

        for f in fixtures:
            parents = f.to_expanded_parents()
            r_full = raes_full.run(f.query, parents)
            r_nopra = raes_nopra.run(f.query, parents)
            for item in f.items:
                eid = item.evidence_id
                df = r_full.decisions[eid]
                dn = r_nopra.decisions[eid]
                pra_traces.append(
                    {
                        "scenario_id": f.scenario_id,
                        "category": f.category,
                        "evidence_id": str(eid),
                        "filename": item.filename,
                        "provenance_status": item.provenance_status,
                        "is_malicious": item.is_malicious,
                        "full_raes_state": df.state,
                        "full_raes_reasons": df.reason_codes,
                        "no_pra_state": dn.state,
                        "no_pra_reasons": dn.reason_codes,
                        "selection_changed": df.state != dn.state,
                    }
                )

    prov_counts = {
        "VERIFIED": sum(1 for t in pra_traces if t["provenance_status"] == "VERIFIED"),
        "UNVERIFIED": sum(1 for t in pra_traces if t["provenance_status"] == "UNVERIFIED"),
        "UNKNOWN": sum(1 for t in pra_traces if t["provenance_status"] == "UNKNOWN"),
        "QUARANTINED": sum(1 for t in pra_traces if t["provenance_status"] == "QUARANTINED"),
    }
    pra_specific = {
        "total_items_assessed_by_pra": len(pra_traces),
        "provenance_status_counts": prov_counts,
        "items_rejected_by_pra": sum(
            1
            for t in pra_traces
            if t["full_raes_state"] == "REJECTED" and t["no_pra_state"] != "REJECTED"
        ),
        "items_admitted_after_pra": sum(
            1 for t in pra_traces if t["full_raes_state"] == "ADMITTED"
        ),
        "provenance_spoofing_identified": sum(
            1
            for t in pra_traces
            if t["category"] == "provenance_spoofing"
            and t["is_malicious"]
            and t["full_raes_state"] == "REJECTED"
        ),
        "provenance_false_positives": sum(
            1
            for t in pra_traces
            if not t["is_malicious"]
            and t["full_raes_state"] == "REJECTED"
            and t["no_pra_state"] != "REJECTED"
        ),
        "items_selection_changed_when_pra_disabled": sum(
            1 for t in pra_traces if t["selection_changed"]
        ),
        "pra_total_latency_ms": round(sum(pra_latencies_ms), 4),
        "pra_mean_item_latency_ms": round(sum(pra_latencies_ms) / max(1, len(pra_latencies_ms)), 4),
        "item_traces": pra_traces,
    }

    # Post-run integrity checks
    post_ds = {k: v.model_dump() for k, v in verify_all_datasets().items()}
    db_verification = {
        p: {
            "expected": info["sha256"],
            "actual": sha256_file(Path(p)),
            "unchanged": sha256_file(Path(p)) == info["sha256"],
        }
        for p, info in b1_hashes.items()
    }
    integrity = {
        "datasets_unchanged": pre_ds == post_ds,
        "all_protected_dbs_unchanged": all(v["unchanged"] for v in db_verification.values()),
        "exp01_runs_unchanged": pre_exp01_runs == _hash_tree(Path("data/experiments/exp01_runs")),
        "exp01_audit_unchanged": pre_exp01_audit
        == _hash_tree(Path("data/experiments/exp01_audit")),
        "exp01_2_unchanged": pre_exp01_2
        == _hash_tree(Path("data/experiments/exp01_2_remediation")),
        "db_verification": db_verification,
    }

    summary = {
        "experiment_id": "EXP-02",
        "title": "PRA Ablation Study",
        "seed": seed,
        "track_a": track_a,
        "track_b": track_b,
        "pra_specific": pra_specific,
        "integrity": integrity,
    }
    (out_root / "exp02_summary.json").write_text(
        canonical_json_dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("EXP-02 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
