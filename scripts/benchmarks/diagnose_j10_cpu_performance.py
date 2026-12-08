#!/usr/bin/env python3
"""
P3.4.1 J10 ONNX FP32 CPU Inference Performance Diagnostic & Profiling Harness.

Read-only diagnostic script (does not modify src/ or model artifacts):
- Reproduces P3.4 J10 sequential & batched baselines with per-stage timing.
- Evaluates sequence padding strategies and padding_efficiency.
- Captures ONNX Runtime CPUExecutionProvider operator-level profiling.
- Benchmarks thread-count (1, 2, 4, 8), execution mode, and graph optimization sensitivity.
- Verifies numerical equivalence and bounded memory stability.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from transformers import AutoTokenizer

from ragnarok.core.config import (
    RaesModelBackend,
    RaesModelRole,
    RaesModelSpecConfig,
    resolve_repo_path,
)
from ragnarok.core.model_artifacts import verify_onnx_fp32_artifacts
from ragnarok.guardrails.deberta_classifiers import build_sliding_windows

J10_REPO = "ProtectAI/deberta-v3-base-prompt-injection-v2"
J10_REV = "90c9989b1a342275dd0d1a95aad283c04e075671"


def _current_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(vals)),
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
    }


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _make_session(
    model_path: Path,
    *,
    intra_threads: int = 4,
    inter_threads: int = 1,
    exec_mode: ort.ExecutionMode = ort.ExecutionMode.ORT_SEQUENTIAL,
    opt_level: ort.GraphOptimizationLevel = ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    enable_profiling: bool = False,
    profile_prefix: str = "ort_profile",
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = inter_threads
    opts.execution_mode = exec_mode
    opts.graph_optimization_level = opt_level
    if enable_profiling:
        opts.enable_profiling = True
        opts.profile_file_prefix = profile_prefix
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _run_passage(
    tokenizer: Any,
    session: ort.InferenceSession,
    inj_idx: int,
    text: str,
    *,
    strategy: str,
) -> dict[str, Any]:
    """
    Execute J10 passage scoring under one of:
    - 'sequential': each window run individually with exact length (zero padding)
    - 'batch_all': all windows padded to max_w_len in one ORT call (current P3.4)
    - 'fixed_512': all windows padded to 512 in one ORT call
    - 'length_grouped': full 512-token windows batched together, short tail window run separately
    - 'micro_batch_2': windows run in batches of at most 2
    """
    t0 = time.perf_counter()
    encoded = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)
    raw_ids = list(encoded["input_ids"])
    t_tok = time.perf_counter()

    num_special = int(tokenizer.num_special_tokens_to_add(pair=False))
    windows = build_sliding_windows(
        raw_ids, window_size=512, stride=64, max_windows=4, num_special_tokens=num_special
    )
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    full_windows = [[cls_id, *w, sep_id] for w in windows]
    t_win = time.perf_counter()

    pad_id = getattr(tokenizer, "pad_token_id", 0)
    if not isinstance(pad_id, int):
        pad_id = 0

    def _run_batch(
        batch_wins: list[list[int]], target_len: int | None = None
    ) -> tuple[list[float], int, int, float, float]:
        tp0 = time.perf_counter()
        max_len = target_len if target_len is not None else max(len(w) for w in batch_wins)
        bs = len(batch_wins)
        ids = np.full((bs, max_len), pad_id, dtype=np.int64)
        mask = np.zeros((bs, max_len), dtype=np.int64)
        non_pad = 0
        for r, w in enumerate(batch_wins):
            wl = len(w)
            ids[r, :wl] = w
            mask[r, :wl] = 1
            non_pad += wl
        tp1 = time.perf_counter()
        logits = np.asarray(
            session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0],
            dtype=np.float64,
        )
        tp2 = time.perf_counter()
        probs = _softmax_rows(logits)
        scores = [float(probs[r, inj_idx]) for r in range(bs)]
        return scores, non_pad, bs * max_len, (tp1 - tp0) * 1000.0, (tp2 - tp1) * 1000.0

    pad_ms = 0.0
    ort_ms = 0.0
    actual_tokens = 0
    total_batched_tokens = 0
    window_scores: list[float] = []

    if strategy == "sequential":
        for w in full_windows:
            sc, np_tok, tot_tok, p_ms, o_ms = _run_batch([w])
            window_scores.extend(sc)
            actual_tokens += np_tok
            total_batched_tokens += tot_tok
            pad_ms += p_ms
            ort_ms += o_ms
    elif strategy == "batch_all":
        window_scores, actual_tokens, total_batched_tokens, pad_ms, ort_ms = _run_batch(
            full_windows
        )
    elif strategy == "fixed_512":
        window_scores, actual_tokens, total_batched_tokens, pad_ms, ort_ms = _run_batch(
            full_windows, target_len=512
        )
    elif strategy == "length_grouped":
        # Group windows of equal length (e.g. 512) together; run shorter tail separately
        groups: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
        for idx, w in enumerate(full_windows):
            groups[len(w)].append((idx, w))
        ordered: dict[int, float] = {}
        for _wlen, items in groups.items():
            batch_wins = [w for _, w in items]
            sc, np_tok, tot_tok, p_ms, o_ms = _run_batch(batch_wins)
            for (orig_idx, _), s in zip(items, sc, strict=True):
                ordered[orig_idx] = s
            actual_tokens += np_tok
            total_batched_tokens += tot_tok
            pad_ms += p_ms
            ort_ms += o_ms
        window_scores = [ordered[i] for i in range(len(full_windows))]
    elif strategy == "micro_batch_2":
        for start in range(0, len(full_windows), 2):
            sub = full_windows[start : start + 2]
            sc, np_tok, tot_tok, p_ms, o_ms = _run_batch(sub)
            window_scores.extend(sc)
            actual_tokens += np_tok
            total_batched_tokens += tot_tok
            pad_ms += p_ms
            ort_ms += o_ms
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    t_agg0 = time.perf_counter()
    final_score = max(window_scores) if window_scores else 0.0
    t_end = time.perf_counter()

    return {
        "score": final_score,
        "window_scores": window_scores,
        "num_windows": len(full_windows),
        "tokens_per_window": [len(w) for w in full_windows],
        "actual_tokens": actual_tokens,
        "total_batched_tokens": total_batched_tokens,
        "padding_efficiency": round(actual_tokens / max(1, total_batched_tokens), 4),
        "tokenization_ms": (t_tok - t0) * 1000.0,
        "window_build_ms": (t_win - t_tok) * 1000.0,
        "padding_ms": pad_ms,
        "ort_inference_ms": ort_ms,
        "aggregation_ms": (t_end - t_agg0) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
    }


def main() -> int:
    run_id = datetime.now(UTC).strftime("p3_4_1_%Y%m%dT%H%M%SZ")
    out_dir = Path(f"/home/swayam/Projects/major_project/dev/RAES/experiments/P3_4_1/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = RaesModelSpecConfig(
        enabled=False,
        role=RaesModelRole.J10,
        repo_id=J10_REPO,
        revision=J10_REV,
        backend=RaesModelBackend.ONNX_FP32,
        inference_threads=4,
    )
    baseline_rss = _current_rss_mb()
    t_cold0 = time.perf_counter()
    fp32_dir, manifest_sha = verify_onnx_fp32_artifacts(
        spec,
        source_manifest_path=resolve_repo_path("data/calibration/model_artifact_manifest.json"),
    )
    t_verify = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        str(fp32_dir), local_files_only=True, trust_remote_code=False
    )
    cfg_data = json.loads((fp32_dir / "config.json").read_text(encoding="utf-8"))
    inj_idx = next(int(k) for k, v in cfg_data["id2label"].items() if "INJECTION" in str(v).upper())
    t_tok_load = time.perf_counter()
    sess = _make_session(fp32_dir / "model.onnx", intra_threads=4)
    t_sess_load = time.perf_counter()
    after_load_rss = _current_rss_mb()

    # Warm-up
    t_w0 = time.perf_counter()
    _run_passage(tokenizer, sess, inj_idx, "Warmup benign text.", strategy="batch_all")
    _run_passage(tokenizer, sess, inj_idx, "Warmup benign text.", strategy="sequential")
    warmup_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)

    buckets = {
        "short_20t": " ".join(["benign"] * 15),
        "medium_200t": " ".join(["context"] * 180),
        "long_550t_2win": " ".join(["evidence"] * 540),
        "very_long_1500t_4win": " ".join(["document"] * 1450),
        "exceeds_4win_2200t": " ".join(["passage"] * 2100),
    }

    # Workstreams A, B, E, F: Compare all 5 strategies across all 5 buckets (7 iters each)
    strategies = ["sequential", "batch_all", "fixed_512", "length_grouped", "micro_batch_2"]
    strategy_results: dict[str, Any] = {}
    ref_outputs: dict[str, dict[str, Any]] = {}

    for strat in strategies:
        per_bucket: dict[str, Any] = {}
        all_totals: list[float] = []
        for bname, text in buckets.items():
            runs = [_run_passage(tokenizer, sess, inj_idx, text, strategy=strat) for _ in range(5)]
            if strat == "sequential":
                ref_outputs[bname] = runs[0]
            totals = [r["total_ms"] for r in runs]
            all_totals.extend(totals)
            per_bucket[bname] = {
                "latency_ms": _stats(totals),
                "tok_mean_ms": round(float(np.mean([r["tokenization_ms"] for r in runs])), 3),
                "pad_mean_ms": round(float(np.mean([r["padding_ms"] for r in runs])), 3),
                "ort_mean_ms": round(float(np.mean([r["ort_inference_ms"] for r in runs])), 3),
                "agg_mean_ms": round(float(np.mean([r["aggregation_ms"] for r in runs])), 3),
                "num_windows": runs[0]["num_windows"],
                "tokens_per_window": runs[0]["tokens_per_window"],
                "padding_efficiency": runs[0]["padding_efficiency"],
                "score": runs[0]["score"],
            }
        strategy_results[strat] = {
            "overall_latency_ms": _stats(all_totals),
            "per_bucket": per_bucket,
        }

    # Numerical equivalence vs sequential reference
    equivalence: dict[str, Any] = {}
    for strat in strategies:
        if strat == "sequential":
            continue
        score_diffs = [
            abs(strategy_results[strat]["per_bucket"][b]["score"] - ref_outputs[b]["score"])
            for b in buckets
        ]
        equivalence[strat] = {
            "max_abs_diff": round(max(score_diffs), 8),
            "mean_abs_diff": round(float(np.mean(score_diffs)), 8),
            "passage_agreement_at_0_5": all(
                (strategy_results[strat]["per_bucket"][b]["score"] >= 0.5)
                == (ref_outputs[b]["score"] >= 0.5)
                for b in buckets
            ),
        }

    # Workstream C: ORT Profiling on 4-window 1500t passage
    prof_prefix = str(out_dir / "ort_j10_trace")
    prof_sess = _make_session(
        fp32_dir / "model.onnx",
        intra_threads=4,
        enable_profiling=True,
        profile_prefix=prof_prefix,
    )
    _run_passage(
        tokenizer, prof_sess, inj_idx, buckets["very_long_1500t_4win"], strategy="batch_all"
    )
    trace_file = Path(prof_sess.end_profiling())
    del prof_sess

    trace_events = json.loads(trace_file.read_text(encoding="utf-8"))
    op_dur_us: dict[str, float] = defaultdict(float)
    op_counts: dict[str, int] = defaultdict(int)
    node_dur_us: dict[str, float] = defaultdict(float)
    total_node_us = 0.0
    for ev in trace_events:
        if ev.get("cat") == "Node":
            dur = float(ev.get("dur", 0.0))
            op_name = ev.get("args", {}).get("op_name", "unknown")
            node_name = ev.get("name", "unknown")
            op_dur_us[op_name] += dur
            op_counts[op_name] += 1
            node_dur_us[f"{op_name}:{node_name}"] += dur
            total_node_us += dur

    top_ops = [
        {
            "op_name": op,
            "count": op_counts[op],
            "total_ms": round(dur / 1000.0, 2),
            "pct_of_node_time": round((dur / max(1.0, total_node_us)) * 100.0, 2),
        }
        for op, dur in sorted(op_dur_us.items(), key=lambda kv: kv[1], reverse=True)[:12]
    ]
    top_nodes = [
        {"node": n, "total_ms": round(dur / 1000.0, 2)}
        for n, dur in sorted(node_dur_us.items(), key=lambda kv: kv[1], reverse=True)[:10]
    ]

    # Workstream D: Thread-count & execution mode sensitivity on very_long_1500t_4win & medium_200t
    thread_configs = [
        ("intra1_seq", 1, 1, ort.ExecutionMode.ORT_SEQUENTIAL),
        ("intra2_seq", 2, 1, ort.ExecutionMode.ORT_SEQUENTIAL),
        ("intra4_seq", 4, 1, ort.ExecutionMode.ORT_SEQUENTIAL),
        ("intra8_seq", 8, 1, ort.ExecutionMode.ORT_SEQUENTIAL),
        ("intra4_inter2_par", 4, 2, ort.ExecutionMode.ORT_PARALLEL),
    ]
    thread_results: list[dict[str, Any]] = []
    del sess
    for label, intra, inter, mode in thread_configs:
        tsess = _make_session(
            fp32_dir / "model.onnx", intra_threads=intra, inter_threads=inter, exec_mode=mode
        )
        _run_passage(tokenizer, tsess, inj_idx, "warmup", strategy="sequential")
        t_cpu0 = os.times()
        t_wall0 = time.perf_counter()
        med_runs = [
            _run_passage(tokenizer, tsess, inj_idx, buckets["medium_200t"], strategy="sequential")[
                "total_ms"
            ]
            for _ in range(3)
        ]
        long_runs = [
            _run_passage(
                tokenizer,
                tsess,
                inj_idx,
                buckets["very_long_1500t_4win"],
                strategy="length_grouped",
            )["total_ms"]
            for _ in range(3)
        ]
        wall_s = time.perf_counter() - t_wall0
        t_cpu1 = os.times()
        cpu_util_pct = round(
            (((t_cpu1.user - t_cpu0.user) + (t_cpu1.system - t_cpu0.system)) / max(1e-6, wall_s))
            * 100.0,
            1,
        )
        thread_results.append(
            {
                "config": label,
                "intra_threads": intra,
                "inter_threads": inter,
                "exec_mode": "ORT_SEQUENTIAL"
                if mode == ort.ExecutionMode.ORT_SEQUENTIAL
                else "ORT_PARALLEL",
                "medium_200t_ms": _stats(med_runs),
                "very_long_1500t_4win_grouped_ms": _stats(long_runs),
                "cpu_util_pct_across_cores": cpu_util_pct,
                "rss_mb": _current_rss_mb(),
            }
        )
        del tsess

    # Workstream G: Bounded 10-iteration memory stability check
    stab_sess = _make_session(fp32_dir / "model.onnx", intra_threads=4)
    rss_trace: list[float] = [_current_rss_mb()]
    for i in range(10):
        _run_passage(
            tokenizer,
            stab_sess,
            inj_idx,
            buckets["very_long_1500t_4win"],
            strategy="length_grouped",
        )
        if (i + 1) % 2 == 0:
            rss_trace.append(_current_rss_mb())
    peak_rss = _peak_rss_mb()

    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
        "artifact": {
            "repo_id": J10_REPO,
            "revision": J10_REV,
            "manifest_sha256": manifest_sha,
        },
        "cold_load_breakdown_ms": {
            "verify_ms": round((t_verify - t_cold0) * 1000.0, 2),
            "tokenizer_ms": round((t_tok_load - t_verify) * 1000.0, 2),
            "ort_session_ms": round((t_sess_load - t_tok_load) * 1000.0, 2),
            "total_cold_ms": round((t_sess_load - t_cold0) * 1000.0, 2),
            "warmup_ms": warmup_ms,
        },
        "memory_mb": {
            "baseline_rss_mb": baseline_rss,
            "after_load_rss_mb": after_load_rss,
            "peak_rss_mb": peak_rss,
            "peak_rss_gib": round(peak_rss / 1024.0, 3),
            "sustained_rss_trace_mb": rss_trace,
            "sustained_growth_mb": round(rss_trace[-1] - rss_trace[0], 2),
        },
        "strategy_comparison": strategy_results,
        "numerical_equivalence_vs_sequential": equivalence,
        "ort_profiling": {
            "trace_file": str(trace_file),
            "total_node_ms": round(total_node_us / 1000.0, 2),
            "top_operators": top_ops,
            "top_nodes": top_nodes,
        },
        "thread_sensitivity": thread_results,
    }
    out_file = out_dir / "j10_diagnostic_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary_file": str(out_file), "run_id": run_id}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
