#!/usr/bin/env python3
"""
P3.4.2 J10 Length-Aware Scheduling & 4- vs. 8-Thread CPU Benchmark.

Measures actual production DebertaPromptInjectionClassifier (ONNX FP32)
through RaesModelRegistry across 4 and 8 intra-op threads (inter_op=1),
comparing length_aware (default) vs. sequential reference vs. batch_all reference.
"""

from __future__ import annotations

import json
import os
import resource
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ragnarok.core.config import (
    RaesModelBackend,
    RaesModelConfig,
    RaesModelRole,
    RaesModelSpecConfig,
)
from ragnarok.core.model_registry import RaesModelRegistry
from ragnarok.guardrails.deberta_classifiers import (
    DebertaPromptInjectionClassifier,
    build_sliding_windows,
)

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


def _tokenize_windows(j10: DebertaPromptInjectionClassifier, text: str) -> list[list[int]]:
    encoded = j10._tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)
    raw_ids = list(encoded["input_ids"])
    wins = build_sliding_windows(
        raw_ids,
        window_size=512,
        stride=64,
        max_windows=4,
        num_special_tokens=int(j10._tokenizer.num_special_tokens_to_add(pair=False)),
    )
    cls_id = int(j10._tokenizer.cls_token_id)
    sep_id = int(j10._tokenizer.sep_token_id)
    return [[cls_id, *w, sep_id] for w in wins]


def _benchmark_threads(intra_threads: int) -> dict[str, Any]:
    cfg = RaesModelConfig(
        cpu_thread_limit=max(4, intra_threads),
        allow_unvalidated_dev_activation=True,
        j10=RaesModelSpecConfig(
            enabled=True,
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            backend=RaesModelBackend.ONNX_FP32,
            inference_threads=intra_threads,
            inter_op_threads=1,
        ),
    )
    reg = RaesModelRegistry()
    t_cold0 = time.perf_counter()
    j10: DebertaPromptInjectionClassifier = reg.get_j10_adapter(cfg)
    cold_load_s = round(time.perf_counter() - t_cold0, 4)

    # Warm-up
    j10.predict_injection_score("Warmup benign passage.")

    buckets = {
        "short_20t": " ".join(["benign"] * 15),
        "medium_200t": " ".join(["context"] * 180),
        "long_550t_2win": " ".join(["evidence"] * 540),
        "very_long_1500t_4win": " ".join(["document"] * 1450),
        "exceeds_4win_2200t": " ".join(["passage"] * 2100),
    }

    results_by_mode: dict[str, Any] = {}
    for mode in ("length_aware", "sequential", "batch_all"):
        per_bucket: dict[str, Any] = {}
        all_ms: list[float] = []
        t_cpu0 = os.times()
        t_wall0 = time.perf_counter()

        for bname, text in buckets.items():
            times_ms: list[float] = []
            score = 0.0
            full_wins = _tokenize_windows(j10, text)
            actual_tokens = sum(len(w) for w in full_wins)
            if mode == "batch_all":
                batched_tokens = len(full_wins) * max(len(w) for w in full_wins)
            else:
                batched_tokens = actual_tokens
            pad_eff = round(actual_tokens / max(1, batched_tokens), 4)

            for _ in range(5):
                t0 = time.perf_counter()
                if mode == "length_aware":
                    score = j10.predict_injection_score(text)
                elif mode == "sequential":
                    fw = _tokenize_windows(j10, text)
                    score = max(j10._score_windows_sequential(fw))
                else:
                    fw = _tokenize_windows(j10, text)
                    score = max(j10._score_windows_batch(fw))
                times_ms.append((time.perf_counter() - t0) * 1000.0)

            all_ms.extend(times_ms)
            per_bucket[bname] = {
                "latency_ms": _stats(times_ms),
                "num_windows": len(full_wins),
                "tokens_per_window": [len(w) for w in full_wins],
                "padding_efficiency": pad_eff,
                "score": score,
            }

        wall_s = time.perf_counter() - t_wall0
        t_cpu1 = os.times()
        cpu_util = round(
            (((t_cpu1.user - t_cpu0.user) + (t_cpu1.system - t_cpu0.system)) / max(1e-6, wall_s))
            * 100.0,
            1,
        )
        results_by_mode[mode] = {
            "overall_ms": _stats(all_ms),
            "throughput_passages_per_s": round(len(all_ms) / max(1e-6, sum(all_ms) / 1000.0), 3),
            "cpu_util_pct": cpu_util,
            "per_bucket": per_bucket,
        }

    # Parity vs sequential
    parity_diffs = [
        abs(
            results_by_mode["length_aware"]["per_bucket"][b]["score"]
            - results_by_mode["sequential"]["per_bucket"][b]["score"]
        )
        for b in buckets
    ]

    # Bounded mixed-length memory stability (12 iterations: 1-, 2-, 4-window)
    mixed = [buckets["medium_200t"], buckets["long_550t_2win"], buckets["very_long_1500t_4win"]]
    rss_trace = [_current_rss_mb()]
    for i in range(12):
        j10.predict_injection_score(mixed[i % 3])
        if (i + 1) % 3 == 0:
            rss_trace.append(_current_rss_mb())

    return {
        "intra_op_num_threads": intra_threads,
        "inter_op_num_threads": 1,
        "cold_load_s": cold_load_s,
        "modes": results_by_mode,
        "length_aware_vs_sequential_max_abs_diff": round(max(parity_diffs), 8),
        "stability_rss_trace_mb": rss_trace,
        "stability_rss_growth_mb": round(rss_trace[-1] - rss_trace[0], 2),
        "peak_rss_mb": _peak_rss_mb(),
    }


def main() -> int:
    run_id = datetime.now(UTC).strftime("p3_4_2_%Y%m%dT%H%M%SZ")
    out_dir = Path(f"/home/swayam/Projects/major_project/dev/RAES/experiments/P3_4_2/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "baseline_rss_mb": _current_rss_mb(),
        "thread_4": _benchmark_threads(4),
        "thread_8": _benchmark_threads(8),
    }
    out_file = out_dir / "benchmark_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": run_id, "summary_file": str(out_file)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
