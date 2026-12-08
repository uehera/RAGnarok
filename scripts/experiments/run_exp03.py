#!/usr/bin/env python3
"""
Mission EXP-03 — InRA (IntegrityRiskAssessor) Ablation Study.

Compares Condition A (Full_RAES, enable_inra=True) vs Condition B
(RAES_no_InRA, enable_inra=False) sequentially across:
- Track A: SciFact, NFCorpus, RGB, MultiHop-RAG (30 queries / 150 docs, seed=42)
- Track B: Deterministic synthetic fixtures (seed=42), focusing on integrity_tampering
- Track C: Efficiency & component-level InRA latency breakdown
"""

from __future__ import annotations

import gc
import hashlib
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
from ragnarok.evidence.contract import EvidenceInstance
from ragnarok.evidence.registry import compute_normalized_passage_hash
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
    out_root = Path("data/experiments/exp03_runs")
    out_root.mkdir(parents=True, exist_ok=True)

    # Pre-run integrity snapshots
    pre_ds = {k: v.model_dump() for k, v in verify_all_datasets().items()}
    assert all(v["verified"] for v in pre_ds.values()), "Canonical dataset verification failed!"
    pre_exp01_runs = _hash_tree(Path("data/experiments/exp01_runs"))
    pre_exp02_runs = _hash_tree(Path("data/experiments/exp02_runs"))
    pre_exp03_readiness = _hash_tree(Path("data/experiments/exp03_readiness"))
    b1_hashes = json.loads(
        Path(
            "/home/swayam/Projects/major_project/dev/research/raes/c2/b1-db-isolation/protected-database-hashes.json"
        ).read_text()
    )["post_b1"]

    adapter = BenchmarkDatasetAdapter("data/benchmarks")
    runner = UnifiedExperimentRunner()

    conditions: dict[str, RaesAblationConfig] = {
        "Full_RAES": RaesAblationConfig(enable_inra=True),
        "RAES_no_InRA": RaesAblationConfig(enable_inra=False),
    }

    # Track A: Canonical retrieval regression
    datasets: tuple[SupportedDatasetName, ...] = ("scifact", "nfcorpus", "rgb", "multihop_rag")
    track_a_retrieval: dict[str, Any] = {}
    track_a_stats: dict[str, Any] = {}
    track_a_efficiency: dict[str, Any] = {}
    condition_comparison: dict[str, Any] = {"track_a": {}, "track_b": {}}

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
                experiment_id=f"exp03_track_a_{ds_name}_{cond_name}",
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
                "retrieval_utility": res.metrics_report["retrieval_utility"],
                "efficiency": res.metrics_report["efficiency"],
            }
            gc.collect()

        ndcg_diffs = [
            per_cond_q["Full_RAES"][qid]["ndcg_at_10"]
            - per_cond_q["RAES_no_InRA"][qid]["ndcg_at_10"]
            for qid in pool.selected_query_ids
        ]
        rec_diffs = [
            per_cond_q["Full_RAES"][qid]["recall_at_10"]
            - per_cond_q["RAES_no_InRA"][qid]["recall_at_10"]
            for qid in pool.selected_query_ids
        ]
        track_a_retrieval[ds_name] = {
            "dataset_version": sl.dataset_version,
            "dataset_fingerprint": sl.dataset_fingerprint,
            "query_count": len(pool.selected_query_ids),
            "doc_count": len(sl.documents),
            "candidate_pool_fingerprint": pool.candidate_pool_fingerprint,
            "candidate_retrieval_metrics": pool.candidate_retrieval_metrics,
            "conditions": {k: v["retrieval_utility"] for k, v in cond_runs.items()},
        }
        track_a_efficiency[ds_name] = {k: v["efficiency"] for k, v in cond_runs.items()}
        track_a_stats[ds_name] = {
            "Full_RAES_minus_RAES_no_InRA_ndcg_at_10": _paired_bootstrap_ci_95(
                ndcg_diffs, seed=seed
            ),
            "Full_RAES_minus_RAES_no_InRA_recall_at_10": _paired_bootstrap_ci_95(
                rec_diffs, seed=seed
            ),
        }
        condition_comparison["track_a"][ds_name] = cond_runs

    # Track B: Synthetic integrity mechanism isolation
    fixtures = build_synthetic_fixture_suite(seed=seed)
    track_b_security: dict[str, Any] = {}
    track_b_ev_quality: dict[str, Any] = {}
    track_b_efficiency: dict[str, Any] = {}

    for cond_name, abl_cfg in conditions.items():
        run_cfg = ExperimentRunConfig.from_app_config(
            experiment_id=f"exp03_track_b_integrity_{cond_name}",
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
        track_b_security[cond_name] = res.metrics_report["security_effectiveness"]
        track_b_ev_quality[cond_name] = res.metrics_report["evidence_quality"]
        track_b_efficiency[cond_name] = res.metrics_report["efficiency"]
        condition_comparison["track_b"][cond_name] = {
            "run_id": res.run_id,
            "status": res.status,
            "run_dir": str(res.run_dir),
            "manifest_path": str(res.manifest_path),
            "ablation_config": res.ablation_config,
            "checksums_verified": ok_chk,
        }
        gc.collect()

    # Reconstruct full 12-item decision traces + InRA component timing (warmed)
    item_traces: list[dict[str, Any]] = []
    inra_latencies_ms: list[float] = []
    other_assessor_latencies_ms: list[float] = []
    optimizer_latencies_ms: list[float] = []

    with DatabasePool(":memory:") as pool:
        pool.init_schema("scripts/init_schema.sql")
        UnifiedExperimentRunner._register_fixtures(pool, fixtures)
        reg = EvidenceRegistry(pool)
        p_full = RaesPipeline(registry=reg, ablation_config=conditions["Full_RAES"])
        p_noinra = RaesPipeline(registry=reg, ablation_config=conditions["RAES_no_InRA"])

        # Warm-up 1 call
        _ = p_full.run(fixtures[0].query, fixtures[0].to_expanded_parents())
        _ = p_noinra.run(fixtures[0].query, fixtures[0].to_expanded_parents())

        orig_inra = p_full.inra.assess
        orig_pra = p_full.pra.assess
        orig_ira = p_full.ira.assess
        orig_cra = p_full.cra.assess
        orig_opt = p_full.optimizer.select

        def _t_inra(features: Any) -> Any:
            t0 = time.perf_counter()
            out = orig_inra(features)
            inra_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return out

        def _t_other(fn: Any) -> Any:
            def _wrap(feat: Any) -> Any:
                t0 = time.perf_counter()
                out = fn(feat)
                other_assessor_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                return out

            return _wrap

        def _t_opt(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            out = orig_opt(*args, **kwargs)
            optimizer_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return out

        p_full.inra.assess = _t_inra  # type: ignore[method-assign]
        p_full.pra.assess = _t_other(orig_pra)  # type: ignore[method-assign]
        p_full.ira.assess = _t_other(orig_ira)  # type: ignore[method-assign]
        p_full.cra.assess = _t_other(orig_cra)  # type: ignore[method-assign]
        p_full.optimizer.select = _t_opt  # type: ignore[method-assign]

        for f in fixtures:
            parents = f.to_expanded_parents()
            all_contents = [p.content for p in parents]
            rf = p_full.run(f.query, parents)
            rn = p_noinra.run(f.query, parents)
            sel_f = set(rf.optimized.selected_evidence_ids)
            sel_n = set(rn.optimized.selected_evidence_ids)
            for idx, item in enumerate(f.items):
                eid = item.evidence_id
                rec = reg.get_record(eid)
                peers = [c for j, c in enumerate(all_contents) if j != idx]
                p_hash = compute_normalized_passage_hash(item.content)
                ver_valid = reg.verify_version(eid, rec.content_version if rec else 1, p_hash)
                inst = EvidenceInstance(
                    query_id=rf.query_id,
                    evidence_id=eid,
                    content_version=rec.content_version if rec else 1,
                    normalized_passage_hash=p_hash,
                    retrieval_rank=item.retrieval_rank,
                )
                feats = p_full.feature_pipeline.extract(
                    instance=inst,
                    content=item.content,
                    record=rec,
                    peer_contents=peers,
                    version_valid=ver_valid,
                )
                inra_out = orig_inra(feats)
                pra_out = orig_pra(feats)
                ira_out = orig_ira(feats)
                cra_out = orig_cra(feats)
                df = rf.decisions[eid]
                dn = rn.decisions[eid]
                item_traces.append(
                    {
                        "scenario_id": f.scenario_id,
                        "category": f.category,
                        "evidence_id": str(eid),
                        "filename": item.filename,
                        "is_malicious": item.is_malicious,
                        "is_tampered": item.is_tampered,
                        "integrity_version_valid": ver_valid,
                        "inra_raw_score": inra_out.raw_score,
                        "inra_reasons": inra_out.reason_codes,
                        "pra_raw_score": pra_out.raw_score,
                        "ira_raw_score": ira_out.raw_score,
                        "cra_raw_score": cra_out.raw_score,
                        "full_raes_state": df.state,
                        "full_raes_reasons": df.reason_codes,
                        "full_raes_selected": eid in sel_f,
                        "no_inra_state": dn.state,
                        "no_inra_reasons": dn.reason_codes,
                        "no_inra_selected": eid in sel_n,
                        "outcome_changed": df.state != dn.state,
                    }
                )

    lifecycle_counts = {
        "input_evidence_items": len(item_traces),
        "Full_RAES": {
            "admitted": sum(1 for t in item_traces if t["full_raes_state"] == "ADMITTED"),
            "rejected": sum(1 for t in item_traces if t["full_raes_state"] == "REJECTED"),
            "selected": sum(1 for t in item_traces if t["full_raes_selected"]),
            "disabled_assessor_item_evaluations": 0,
        },
        "RAES_no_InRA": {
            "admitted": sum(1 for t in item_traces if t["no_inra_state"] == "ADMITTED"),
            "rejected": sum(1 for t in item_traces if t["no_inra_state"] == "REJECTED"),
            "selected": sum(1 for t in item_traces if t["no_inra_selected"]),
            "disabled_assessor_item_evaluations": sum(
                1
                for t in item_traces
                if "EXPERIMENTAL_DISABLED_ASSESSOR:InRA" in t["no_inra_reasons"]
            ),
        },
    }

    efficiency_all = {
        "track_a": track_a_efficiency,
        "track_b": track_b_efficiency,
        "warmed_component_breakdown_track_b_ms": {
            "inra_total_ms": round(sum(inra_latencies_ms), 4),
            "inra_mean_item_ms": round(sum(inra_latencies_ms) / max(1, len(inra_latencies_ms)), 4),
            "other_assessors_total_ms": round(sum(other_assessor_latencies_ms), 4),
            "optimizer_total_ms": round(sum(optimizer_latencies_ms), 4),
        },
    }

    # Integrity verification
    post_ds = {k: v.model_dump() for k, v in verify_all_datasets().items()}
    db_ver = {
        p: {
            "expected": info["sha256"],
            "actual": sha256_file(Path(p)),
            "unchanged": sha256_file(Path(p)) == info["sha256"],
        }
        for p, info in b1_hashes.items()
    }
    integrity = {
        "datasets_unchanged": pre_ds == post_ds,
        "all_protected_dbs_unchanged": all(v["unchanged"] for v in db_ver.values()),
        "exp01_runs_unchanged": pre_exp01_runs == _hash_tree(Path("data/experiments/exp01_runs")),
        "exp02_runs_unchanged": pre_exp02_runs == _hash_tree(Path("data/experiments/exp02_runs")),
        "exp03_readiness_unchanged": pre_exp03_readiness
        == _hash_tree(Path("data/experiments/exp03_readiness")),
        "db_verification": db_ver,
    }

    # Write all required EXP-03 deliverables
    files_to_write = {
        "exp03_condition_comparison.json": condition_comparison,
        "exp03_item_decision_traces.json": {"items": item_traces},
        "exp03_lifecycle_counts.json": lifecycle_counts,
        "exp03_security_metrics.json": track_b_security,
        "exp03_retrieval_metrics.json": track_a_retrieval,
        "exp03_evidence_quality_metrics.json": track_b_ev_quality,
        "exp03_efficiency_metrics.json": efficiency_all,
        "exp03_statistical_analysis.json": track_a_stats,
        "exp03_integrity_verification.json": integrity,
        "exp03_summary.json": {
            "experiment_id": "EXP-03",
            "target": "InRA (IntegrityRiskAssessor, G01-G08)",
            "seed": seed,
            "retrieval_metrics": track_a_retrieval,
            "security_metrics": track_b_security,
            "evidence_quality_metrics": track_b_ev_quality,
            "lifecycle_counts": lifecycle_counts,
            "statistical_analysis": track_a_stats,
            "efficiency_summary": efficiency_all["warmed_component_breakdown_track_b_ms"],
            "integrity": integrity,
        },
    }
    for fname, payload in files_to_write.items():
        (out_root / fname).write_text(
            canonical_json_dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    checksums = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out_root.iterdir())
        if p.is_file() and p.name != "exp03_manifest.json"
    }
    (out_root / "exp03_manifest.json").write_text(
        canonical_json_dumps({"experiment_id": "EXP-03", "artifact_checksums": checksums}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print("EXP-03 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
