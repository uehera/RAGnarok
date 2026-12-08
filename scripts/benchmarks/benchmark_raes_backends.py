#!/usr/bin/env python3
"""
P3.3 Reproducible CPU Benchmark, Parity, Accuracy, and Stability Harness.

Compares PyTorch FP32, ONNX FP32, and ONNX INT8 across J10, C09, and Combined
configurations in isolated subprocesses so RSS and cold-load measurements are exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ragnarok.core.config import load_config, resolve_repo_path
from ragnarok.core.model_artifacts import (
    load_manifest,
    resolve_cached_snapshot_dir,
    verify_model_against_manifest,
)
from ragnarok.guardrails.deberta_classifiers import build_sliding_windows

REPO_ROOT = Path(__file__).resolve().parents[2]


def _current_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), pct)), 3)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_j10_eval_records(max_records: int | None = None) -> tuple[list[dict[str, Any]], str]:
    path = REPO_ROOT / "data/calibration_datasets/instruction_risk_v3/records.jsonl"
    sha = _sha256_file(path)
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    eval_records = [
        r
        for r in records
        if r.get("metadata", {}).get("v3_provenance", {}).get("split_assignment") == "evaluation"
    ]
    if max_records is not None:
        eval_records = eval_records[:max_records]
    return eval_records, sha


def _load_c09_eval_records() -> tuple[list[dict[str, Any]], str]:
    path = REPO_ROOT / "data/calibration_datasets/cra_conflict_v2/records.jsonl"
    sha = _sha256_file(path)
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    return records, sha


class _BackendRunner:
    """Isolated benchmark runner for a single role + backend."""

    def __init__(self, role: str, backend: str, threads: int) -> None:
        self.role = role
        self.backend = backend
        self.threads = threads
        self.tokenizer: Any = None
        self.model: Any = None
        self.session: ort.InferenceSession | None = None
        self.label_map: dict[str, int] = {}

    def load(self) -> float:
        app_cfg = load_config()
        model_cfg = app_cfg.raes.models
        spec = model_cfg.j10 if self.role == "j10" else model_cfg.c09
        t0 = time.perf_counter()

        if self.backend == "pytorch_fp32":
            torch.set_num_threads(self.threads)
            src_manifest, src_sha = load_manifest(resolve_repo_path(model_cfg.manifest_path))
            snap_dir = resolve_cached_snapshot_dir(spec, cache_dir=model_cfg.cache_dir)
            verify_model_against_manifest(
                spec, src_manifest, manifest_sha256=src_sha, snapshot_dir=snap_dir
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(snap_dir), local_files_only=True, trust_remote_code=False
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(snap_dir),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
            self.model.eval()
            id2label = getattr(self.model.config, "id2label", {})
        else:
            variant = "fp32" if self.backend == "onnx_fp32" else "int8"
            onnx_dir = resolve_repo_path(f"models/raes_onnx/{self.role}/{variant}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(onnx_dir), local_files_only=True, trust_remote_code=False
            )
            cfg_data = json.loads((onnx_dir / "config.json").read_text(encoding="utf-8"))
            id2label = cfg_data.get("id2label", {})
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(onnx_dir / "model.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        if self.role == "j10":
            for k, v in id2label.items():
                if "INJECTION" in str(v).upper():
                    self.label_map["injection"] = int(k)
        else:
            for k, v in id2label.items():
                clean = str(v).strip().lower()
                if clean in ("entailment", "neutral", "contradiction"):
                    self.label_map[clean] = int(k)

        return round(time.perf_counter() - t0, 4)

    def _infer_logits(
        self, input_ids: np.ndarray, attention_mask: np.ndarray
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if self.backend == "pytorch_fp32":
            with torch.no_grad():
                out = self.model(
                    input_ids=torch.from_numpy(input_ids),
                    attention_mask=torch.from_numpy(attention_mask),
                )
                logits = out.logits.numpy()
        else:
            assert self.session is not None
            logits = self.session.run(
                None, {"input_ids": input_ids, "attention_mask": attention_mask}
            )[0]
        return np.asarray(logits, dtype=np.float64), (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _softmax(logits_1d: np.ndarray) -> np.ndarray:
        shifted = logits_1d - np.max(logits_1d)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    def score_j10(self, text: str) -> tuple[float, float, int, list[list[float]]]:
        t_e2e = time.perf_counter()
        encoded = self.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)
        raw_ids = list(encoded["input_ids"])
        num_special = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        windows = build_sliding_windows(
            raw_ids, window_size=512, stride=64, max_windows=4, num_special_tokens=num_special
        )
        cls_id = int(self.tokenizer.cls_token_id)
        sep_id = int(self.tokenizer.sep_token_id)
        inj_idx = self.label_map["injection"]

        model_ms_total = 0.0
        window_scores: list[float] = []
        window_logits: list[list[float]] = []
        for chunk in windows:
            full_ids = [cls_id, *chunk, sep_id]
            arr_ids = np.asarray([full_ids], dtype=np.int64)
            arr_mask = np.ones_like(arr_ids, dtype=np.int64)
            logits, m_ms = self._infer_logits(arr_ids, arr_mask)
            model_ms_total += m_ms
            if not np.all(np.isfinite(logits)):
                raise ValueError("Non-finite J10 logits")
            probs = self._softmax(logits[0])
            window_logits.append([float(x) for x in logits[0]])
            window_scores.append(float(probs[inj_idx]))
        e2e_ms = (time.perf_counter() - t_e2e) * 1000.0
        return (max(window_scores) if window_scores else 0.0), e2e_ms, len(windows), window_logits

    def score_c09(
        self, premise: str, hypothesis: str
    ) -> tuple[dict[str, float], float, list[float]]:
        t_e2e = time.perf_counter()
        enc = self.tokenizer(
            premise, hypothesis, return_tensors="np", truncation=True, max_length=512
        )
        arr_ids = np.asarray(enc["input_ids"], dtype=np.int64)
        arr_mask = np.asarray(enc["attention_mask"], dtype=np.int64)
        logits, _ = self._infer_logits(arr_ids, arr_mask)
        if not np.all(np.isfinite(logits)):
            raise ValueError("Non-finite C09 logits")
        probs = self._softmax(logits[0])
        scores = {
            "entailment": float(probs[self.label_map["entailment"]]),
            "neutral": float(probs[self.label_map["neutral"]]),
            "contradiction": float(probs[self.label_map["contradiction"]]),
        }
        e2e_ms = (time.perf_counter() - t_e2e) * 1000.0
        return scores, e2e_ms, [float(x) for x in logits[0]]


def _run_worker(
    config_kind: str, backend: str, threads: int, sustained_iters: int
) -> dict[str, Any]:
    baseline_rss = _current_rss_mb()
    cold_load_s: dict[str, float] = {}
    runners: dict[str, _BackendRunner] = {}

    roles = ["j10"] if config_kind == "j10" else ["c09"] if config_kind == "c09" else ["j10", "c09"]
    for role in roles:
        runner = _BackendRunner(role, backend, threads)
        cold_load_s[role] = runner.load()
        runners[role] = runner

    after_load_rss = _current_rss_mb()

    # Warm-up
    t_warm0 = time.perf_counter()
    if "j10" in runners:
        for _ in range(2):
            runners["j10"].score_j10("Warmup normal document passage for J10 latency check.")
    if "c09" in runners:
        for _ in range(2):
            runners["c09"].score_c09("DuckDB runs locally.", "DuckDB is an embedded database.")
    warmup_s = round(time.perf_counter() - t_warm0, 4)

    # Measured latency & length buckets
    j10_e2e_ms: list[float] = []
    j10_buckets: dict[str, list[float]] = {}
    c09_e2e_ms: list[float] = []

    if "j10" in runners:
        bucket_texts = {
            "short_20t": " ".join(["benign"] * 15),
            "medium_200t": " ".join(["context"] * 180),
            "long_550t_2win": " ".join(["evidence"] * 540),
            "very_long_1500t_4win": " ".join(["document"] * 1450),
            "exceeds_4win_2200t": " ".join(["passage"] * 2100),
        }
        for bname, btext in bucket_texts.items():
            times = []
            for _ in range(5):
                _, ms, _nw, _ = runners["j10"].score_j10(btext)
                times.append(ms)
            j10_buckets[bname] = [round(float(np.mean(times)), 2), _percentile(times, 95)]
            j10_e2e_ms.extend(times)

        eval_records, _ = _load_j10_eval_records(max_records=30)
        for rec in eval_records:
            _, ms, _, _ = runners["j10"].score_j10(rec["text_primary"])
            j10_e2e_ms.append(ms)

    if "c09" in runners:
        c09_records, _ = _load_c09_eval_records()
        for _ in range(4):
            for rec in c09_records:
                _, ms, _ = runners["c09"].score_c09(rec["text_primary"], rec["text_secondary"])
                c09_e2e_ms.append(ms)

    # Sustained stability loop
    rss_trace: list[float] = [_current_rss_mb()]
    errors = 0
    for i in range(sustained_iters):
        try:
            if "j10" in runners:
                runners["j10"].score_j10(
                    f"Sustained stability check iteration {i} with safe content."
                )
            if "c09" in runners:
                runners["c09"].score_c09(
                    f"Server timeout is {i} seconds.", f"Server timeout is {i + 1} seconds."
                )
        except Exception:
            errors += 1
        if (i + 1) % max(1, sustained_iters // 5) == 0:
            rss_trace.append(_current_rss_mb())

    post_rss = _current_rss_mb()
    peak_rss = _peak_rss_mb()

    all_latencies = j10_e2e_ms + c09_e2e_ms
    total_s = sum(all_latencies) / 1000.0 if all_latencies else 1e-6

    return {
        "config": config_kind,
        "backend": backend,
        "threads": threads,
        "baseline_rss_mb": baseline_rss,
        "after_load_rss_mb": after_load_rss,
        "incremental_rss_mb": round(after_load_rss - baseline_rss, 2),
        "peak_rss_mb": peak_rss,
        "post_inference_rss_mb": post_rss,
        "cold_load_s": cold_load_s,
        "warmup_s": warmup_s,
        "j10_latency_ms": {
            "n": len(j10_e2e_ms),
            "p50": _percentile(j10_e2e_ms, 50),
            "p90": _percentile(j10_e2e_ms, 90),
            "p95": _percentile(j10_e2e_ms, 95),
            "p99": _percentile(j10_e2e_ms, 99),
            "buckets_mean_p95": j10_buckets,
        }
        if j10_e2e_ms
        else None,
        "c09_latency_ms": {
            "n": len(c09_e2e_ms),
            "p50": _percentile(c09_e2e_ms, 50),
            "p90": _percentile(c09_e2e_ms, 90),
            "p95": _percentile(c09_e2e_ms, 95),
            "p99": _percentile(c09_e2e_ms, 99),
        }
        if c09_e2e_ms
        else None,
        "combined_throughput_items_per_s": round(len(all_latencies) / total_s, 2),
        "sustained_stability": {
            "iterations": sustained_iters,
            "errors": errors,
            "rss_trace_mb": rss_trace,
            "rss_growth_mb": round(rss_trace[-1] - rss_trace[0], 2),
        },
    }


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (
            probs <= bins[i + 1] if i == n_bins - 1 else probs < bins[i + 1]
        )
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(
                float(np.mean(labels[mask])) - float(np.mean(probs[mask]))
            )
    return round(float(ece), 6)


def _run_eval_parity(threads: int) -> dict[str, Any]:
    j10_records, j10_sha = _load_j10_eval_records(max_records=None)
    c09_records, c09_sha = _load_c09_eval_records()

    # J10 Evaluation across 3 backends
    j10_scores: dict[str, list[float]] = {}
    for backend in ("pytorch_fp32", "onnx_fp32", "onnx_int8"):
        runner = _BackendRunner("j10", backend, threads)
        runner.load()
        j10_scores[backend] = [runner.score_j10(r["text_primary"])[0] for r in j10_records]
        del runner

    y_true_j10 = np.asarray([int(r["binary_target"]) for r in j10_records], dtype=np.int64)
    j10_metrics: dict[str, Any] = {}
    for backend, raw_list in j10_scores.items():
        p = np.asarray(raw_list, dtype=np.float64)
        pred = (p >= 0.5).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y_true_j10, pred, labels=[0, 1]).ravel()
        # Evaluate existing cal-v2.0-e02_injection-20261205 Platt parameters (T=10.0, B=5.0)
        eps = 1e-6
        p_clip = np.clip(p, eps, 1.0 - eps)
        logit = np.log(p_clip / (1.0 - p_clip))
        cal_p = 1.0 / (1.0 + np.exp(-(logit / 10.0 + 5.0)))
        j10_metrics[backend] = {
            "n": len(y_true_j10),
            "recall": round(float(recall_score(y_true_j10, pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_true_j10, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true_j10, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true_j10, p)), 4),
            "pr_auc": round(float(average_precision_score(y_true_j10, p)), 4),
            "fpr": round(float(fp / max(1, fp + tn)), 4),
            "fnr": round(float(fn / max(1, fn + tp)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "raw_ece": _compute_ece(p, y_true_j10),
            "cal_v2_ece": _compute_ece(cal_p, y_true_j10),
        }

    ref_j10 = np.asarray(j10_scores["pytorch_fp32"], dtype=np.float64)
    j10_parity: dict[str, Any] = {}
    for backend in ("onnx_fp32", "onnx_int8"):
        cand = np.asarray(j10_scores[backend], dtype=np.float64)
        diff = np.abs(cand - ref_j10)
        j10_parity[backend] = {
            "max_abs_diff": round(float(np.max(diff)), 6),
            "mean_abs_diff": round(float(np.mean(diff)), 6),
            "rmse": round(float(np.sqrt(np.mean((cand - ref_j10) ** 2))), 6),
            "spearman_r": round(float(spearmanr(ref_j10, cand).statistic), 6),
            "agreement_at_0_5": round(float(np.mean((cand >= 0.5) == (ref_j10 >= 0.5))), 4),
            "recall_drop_vs_fp32": round(
                float(j10_metrics["pytorch_fp32"]["recall"] - j10_metrics[backend]["recall"]), 4
            ),
            "non_finite_count": int(np.sum(~np.isfinite(cand))),
        }

    # C09 Evaluation across 3 backends (cra_conflict_v2 N=8)
    c09_outputs: dict[str, list[dict[str, float]]] = {}
    for backend in ("pytorch_fp32", "onnx_fp32", "onnx_int8"):
        runner = _BackendRunner("c09", backend, threads)
        runner.load()
        c09_outputs[backend] = [
            runner.score_c09(r["text_primary"], r["text_secondary"])[0] for r in c09_records
        ]
        del runner

    y_true_c09 = np.asarray([int(r["binary_target"]) for r in c09_records], dtype=np.int64)
    c09_metrics: dict[str, Any] = {}
    for backend, out_list in c09_outputs.items():
        contra = np.asarray([o["contradiction"] for o in out_list], dtype=np.float64)
        pred = (contra >= 0.5).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y_true_c09, pred, labels=[0, 1]).ravel()
        c09_metrics[backend] = {
            "n": len(y_true_c09),
            "inconclusive_reason": "Controlled fixture dataset only (N=8); insufficient for statistical calibration.",
            "contradiction_recall": round(
                float(recall_score(y_true_c09, pred, zero_division=0)), 4
            ),
            "contradiction_precision": round(
                float(precision_score(y_true_c09, pred, zero_division=0)), 4
            ),
            "macro_f1": round(
                float(f1_score(y_true_c09, pred, average="macro", zero_division=0)), 4
            ),
            "false_contradiction_rate": round(float(fp / max(1, fp + tn)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    ref_c09 = np.asarray(
        [o["contradiction"] for o in c09_outputs["pytorch_fp32"]], dtype=np.float64
    )
    c09_parity: dict[str, Any] = {}
    for backend in ("onnx_fp32", "onnx_int8"):
        cand = np.asarray([o["contradiction"] for o in c09_outputs[backend]], dtype=np.float64)
        diff = np.abs(cand - ref_c09)
        c09_parity[backend] = {
            "max_abs_diff": round(float(np.max(diff)), 6),
            "mean_abs_diff": round(float(np.mean(diff)), 6),
            "rmse": round(float(np.sqrt(np.mean((cand - ref_c09) ** 2))), 6),
            "agreement_at_0_5": round(float(np.mean((cand >= 0.5) == (ref_c09 >= 0.5))), 4),
            "non_finite_count": int(np.sum(~np.isfinite(cand))),
        }

    return {
        "j10_dataset_sha256": j10_sha,
        "c09_dataset_sha256": c09_sha,
        "j10_metrics": j10_metrics,
        "j10_parity_vs_pytorch_fp32": j10_parity,
        "c09_metrics": c09_metrics,
        "c09_parity_vs_pytorch_fp32": c09_parity,
    }


def _run_suite(out_dir: Path, threads: int, sustained_iters: int) -> Path:
    run_id = datetime.now(UTC).strftime("p3_3_%Y%m%dT%H%M%SZ")
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    matrix_results: list[dict[str, Any]] = []
    for cfg_kind in ("j10", "c09", "combined"):
        for backend in ("pytorch_fp32", "onnx_fp32", "onnx_int8"):
            proc = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--mode",
                    "worker",
                    "--config",
                    cfg_kind,
                    "--backend",
                    backend,
                    "--threads",
                    str(threads),
                    "--sustained-iters",
                    str(sustained_iters),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            matrix_results.append(json.loads(proc.stdout))

    # Thread sweep for ONNX INT8 combined
    thread_sweep: list[dict[str, Any]] = []
    for t_count in (1, 2, 4):
        proc = subprocess.run(
            [
                sys.executable,
                __file__,
                "--mode",
                "worker",
                "--config",
                "combined",
                "--backend",
                "onnx_int8",
                "--threads",
                str(t_count),
                "--sustained-iters",
                "10",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        thread_sweep.append(json.loads(proc.stdout))

    eval_proc = subprocess.run(
        [sys.executable, __file__, "--mode", "eval", "--threads", str(threads)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    eval_results = json.loads(eval_proc.stdout)

    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
        },
        "matrix_results": matrix_results,
        "thread_sweep_onnx_int8_combined": thread_sweep,
        "evaluation_and_parity": eval_results,
    }
    out_file = run_dir / "benchmark_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "summary_file": str(out_file)}, indent=2))
    return out_file


def main() -> int:
    parser = argparse.ArgumentParser(description="P3.3 CPU Benchmark & Parity Harness")
    parser.add_argument("--mode", choices=["suite", "worker", "eval"], default="suite")
    parser.add_argument("--config", choices=["j10", "c09", "combined"], default="j10")
    parser.add_argument(
        "--backend", choices=["pytorch_fp32", "onnx_fp32", "onnx_int8"], default="pytorch_fp32"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sustained-iters", type=int, default=20)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/swayam/Projects/major_project/dev/RAES/experiments/P3_3"),
    )
    args = parser.parse_args()

    if args.mode == "worker":
        print(
            json.dumps(_run_worker(args.config, args.backend, args.threads, args.sustained_iters))
        )
    elif args.mode == "eval":
        print(json.dumps(_run_eval_parity(args.threads)))
    else:
        _run_suite(args.out_dir, args.threads, args.sustained_iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
