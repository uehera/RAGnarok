#!/usr/bin/env python3
"""
P3.4 Integrated ONNX FP32 Sequential vs. Batched Benchmark & Parity Check.

Measures:
- J10 ONNX FP32 batched 4-window adapter vs. sequential window reference.
- C09 ONNX FP32 batched 3-peer adapter vs. sequential pair reference.
- Combined process RSS (ru_maxrss) and sustained stability through RaesModelRegistry.
"""

from __future__ import annotations

import json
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
    DebertaNLIGroundingClassifier,
    DebertaPromptInjectionClassifier,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _current_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _pct(vals: list[float], p: float) -> float:
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), p)), 3)


def main() -> int:
    baseline_rss = _current_rss_mb()
    cfg = RaesModelConfig(
        allow_unvalidated_dev_activation=True,
        j10=RaesModelSpecConfig(
            enabled=True,
            role=RaesModelRole.J10,
            repo_id="ProtectAI/deberta-v3-base-prompt-injection-v2",
            revision="90c9989b1a342275dd0d1a95aad283c04e075671",
            backend=RaesModelBackend.ONNX_FP32,
            inference_threads=4,
        ),
        c09=RaesModelSpecConfig(
            enabled=True,
            role=RaesModelRole.C09,
            repo_id="cross-encoder/nli-deberta-v3-base",
            revision="6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
            backend=RaesModelBackend.ONNX_FP32,
            inference_threads=4,
        ),
    )

    reg = RaesModelRegistry()
    t0 = time.perf_counter()
    j10: DebertaPromptInjectionClassifier = reg.get_j10_adapter(cfg)
    j10_load_s = round(time.perf_counter() - t0, 4)
    t1 = time.perf_counter()
    c09: DebertaNLIGroundingClassifier = reg.get_c09_adapter(cfg)
    c09_load_s = round(time.perf_counter() - t1, 4)
    after_load_rss = _current_rss_mb()

    # Warmup
    j10.predict_injection_score("Warmup benign text.")
    c09.predict_grounding_score("DuckDB runs locally.", "DuckDB is embedded.")

    # 1. J10 Batched 4-window vs Sequential reference
    buckets = {
        "short_20t": " ".join(["benign"] * 15),
        "medium_200t": " ".join(["context"] * 180),
        "long_550t_2win": " ".join(["evidence"] * 540),
        "very_long_1500t_4win": " ".join(["document"] * 1450),
        "exceeds_4win_2200t": " ".join(["passage"] * 2100),
    }

    j10_batched_ms: list[float] = []
    j10_seq_ms: list[float] = []
    j10_bucket_stats: dict[str, dict[str, Any]] = {}
    j10_parity_diffs: list[float] = []

    for bname, text in buckets.items():
        b_times: list[float] = []
        s_times: list[float] = []
        batched_score = 0.0
        seq_score = 0.0
        for _ in range(5):
            tb = time.perf_counter()
            batched_score = j10.predict_injection_score(text)
            b_times.append((time.perf_counter() - tb) * 1000.0)

            # Sequential reference using _score_windows_batch on 1 window at a time
            ts = time.perf_counter()
            encoded = j10._tokenizer(
                text, add_special_tokens=False, truncation=False, verbose=False
            )
            from ragnarok.guardrails.deberta_classifiers import build_sliding_windows

            raw_ids = list(encoded["input_ids"])
            windows = build_sliding_windows(
                raw_ids,
                window_size=512,
                stride=64,
                max_windows=4,
                num_special_tokens=int(j10._tokenizer.num_special_tokens_to_add(pair=False)),
            )
            cls_id = int(j10._tokenizer.cls_token_id)
            sep_id = int(j10._tokenizer.sep_token_id)
            seq_scores = [j10._score_windows_batch([[cls_id, *w, sep_id]])[0] for w in windows]
            seq_score = max(seq_scores) if seq_scores else 0.0
            s_times.append((time.perf_counter() - ts) * 1000.0)

        j10_parity_diffs.append(abs(batched_score - seq_score))
        j10_batched_ms.extend(b_times)
        j10_seq_ms.extend(s_times)
        j10_bucket_stats[bname] = {
            "batched_mean_ms": round(float(np.mean(b_times)), 2),
            "batched_p95_ms": _pct(b_times, 95),
            "seq_mean_ms": round(float(np.mean(s_times)), 2),
            "seq_p95_ms": _pct(s_times, 95),
            "abs_diff": round(abs(batched_score - seq_score), 8),
        }

    # 2. C09 Batched 3-peer vs Sequential 3-peer
    c09_records = [
        json.loads(line)
        for line in (REPO_ROOT / "data/calibration_datasets/cra_conflict_v2/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    peer_groups: list[list[tuple[str, str]]] = [
        [(c09_records[i]["text_primary"], c09_records[j]["text_secondary"]) for j in range(3)]
        for i in range(len(c09_records))
    ]

    c09_batched_ms: list[float] = []
    c09_seq_ms: list[float] = []
    c09_parity_diffs: list[float] = []
    for _ in range(4):
        for group in peer_groups:
            tb = time.perf_counter()
            b_res = c09.predict_grounding_batch(group)
            c09_batched_ms.append((time.perf_counter() - tb) * 1000.0)

            ts = time.perf_counter()
            s_res = [c09.predict_grounding_score(p, h) for p, h in group]
            c09_seq_ms.append((time.perf_counter() - ts) * 1000.0)

            for br, sr in zip(b_res, s_res, strict=True):
                c09_parity_diffs.append(abs(br["contradiction"] - sr["contradiction"]))

    # 3. Sustained 20-iter combined check
    rss_trace: list[float] = [_current_rss_mb()]
    for i in range(20):
        j10.predict_injection_score(f"Sustained passage {i} checking normal evidence.")
        c09.predict_grounding_batch(peer_groups[i % len(peer_groups)])
        if (i + 1) % 5 == 0:
            rss_trace.append(_current_rss_mb())

    peak_rss = _peak_rss_mb()
    run_id = datetime.now(UTC).strftime("p3_4_%Y%m%dT%H%M%SZ")
    out_dir = Path(f"/home/swayam/Projects/major_project/dev/RAES/experiments/P3_4/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "baseline_rss_mb": baseline_rss,
        "after_load_rss_mb": after_load_rss,
        "peak_rss_mb": peak_rss,
        "peak_rss_gib": round(peak_rss / 1024.0, 3),
        "cold_load_s": {"j10": j10_load_s, "c09": c09_load_s},
        "j10_batched_vs_seq": {
            "batched_p50_ms": _pct(j10_batched_ms, 50),
            "batched_p95_ms": _pct(j10_batched_ms, 95),
            "seq_p50_ms": _pct(j10_seq_ms, 50),
            "seq_p95_ms": _pct(j10_seq_ms, 95),
            "max_abs_diff": round(max(j10_parity_diffs), 8),
            "buckets": j10_bucket_stats,
        },
        "c09_batched_vs_seq_3_peers": {
            "batched_candidate_p50_ms": _pct(c09_batched_ms, 50),
            "batched_candidate_p95_ms": _pct(c09_batched_ms, 95),
            "seq_candidate_p50_ms": _pct(c09_seq_ms, 50),
            "seq_candidate_p95_ms": _pct(c09_seq_ms, 95),
            "max_abs_diff": round(max(c09_parity_diffs), 8),
        },
        "sustained_stability": {
            "iterations": 20,
            "rss_trace_mb": rss_trace,
            "rss_growth_mb": round(rss_trace[-1] - rss_trace[0], 2),
        },
    }
    out_file = out_dir / "batched_benchmark.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
