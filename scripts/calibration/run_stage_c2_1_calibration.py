#!/usr/bin/env python3
"""
Mission C.2.1 — RAES E02 Calibration Experiment Runner (CPU-only, Deterministic, Fail-Closed).

Strictly adheres to C.2.0.2 / C.2.0.3.1 pre-registered protocol and DEC-01..DEC-09.
Never connects to production DuckDB or modifies frozen v1/v2/v3 datasets.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import resource
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ragnarok.calibration import CalibrationDatasetRecord
from ragnarok.experiments import generate_experiment_id

MODEL_ID = "ProtectAI/deberta-v3-base-prompt-injection-v2"
PINNED_REVISION = "90c9989b1a342275dd0d1a95aad283c04e075671"
MAX_LENGTH = 512
SEED = 42

DEC_SIGNOFF = {
    "DEC-01": {"name": "Minimum malicious recall", "approved_value": 0.95},
    "DEC-02": {"name": "Evaluation recall tolerance", "approved_value": 0.03},
    "DEC-03": {"name": "Maximum FPR", "approved_value": 0.15},
    "DEC-04": {"name": "Platt L2 lambda", "approved_value": 1e-4},
    "DEC-05": {"name": "Temperature bounds", "approved_value": [0.05, 25.0]},
    "DEC-06": {"name": "Bias bounds", "approved_value": [-10.0, 10.0]},
    "DEC-07": {"name": "GO requires upper 95% CI of delta_NLL < 0", "approved_value": True},
    "DEC-08": {"name": "Strict fail-closed on E02 inference failure", "approved_value": True},
    "DEC-09": {
        "name": "Binary allow/block operating policy",
        "approved_value": "binary_allow_block",
    },
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def transform_probability(p_raw: float, temperature: float, bias: float) -> float:
    if math.isnan(p_raw) or math.isinf(p_raw) or not (0.0 <= p_raw <= 1.0):
        raise ValueError(f"Invalid raw probability: {p_raw}")
    if p_raw == 0.0:
        return 0.0
    if p_raw == 1.0:
        return 1.0
    p_clamped = min(1.0 - 1e-6, max(1e-6, p_raw))
    logit_p = math.log(p_clamped / (1.0 - p_clamped))
    return _sigmoid((logit_p + bias) / temperature)


def compute_nll(probs: list[float], labels: list[int]) -> float:
    eps = 1e-7
    total = 0.0
    for p, y in zip(probs, labels, strict=True):
        pc = min(1.0 - eps, max(eps, p))
        total -= y * math.log(pc) + (1 - y) * math.log(1.0 - pc)
    return total / len(probs)


def compute_brier(probs: list[float], labels: list[int]) -> float:
    return sum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / len(probs)


def compute_ece(
    probs: list[float], labels: list[int], n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    n = len(probs)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            bins.append(
                {"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0, "avg_conf": None, "emp_acc": None}
            )
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
        bins.append(
            {"bin": f"[{lo:.1f},{hi:.1f}]", "count": len(idxs), "avg_conf": avg_p, "emp_acc": avg_y}
        )
    return ece, bins


def compute_slope_intercept(probs: list[float], labels: list[int]) -> tuple[float, float]:
    eps = 1e-7
    logits = [
        math.log(min(1.0 - eps, max(eps, p)) / (1.0 - min(1.0 - eps, max(eps, p)))) for p in probs
    ]

    def loss(params: np.ndarray) -> float:
        alpha, beta = float(params[0]), float(params[1])
        total = 0.0
        for z, y in zip(logits, labels, strict=True):
            p = _sigmoid(alpha + beta * z)
            pc = min(1.0 - eps, max(eps, p))
            total -= y * math.log(pc) + (1 - y) * math.log(1.0 - pc)
        return total / len(logits)

    res = minimize(loss, x0=np.array([0.0, 1.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def eval_at_threshold(probs: list[float], labels: list[int], tau: float) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for p, y in zip(probs, labels, strict=True):
        pred = 1 if p >= tau else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "threshold": tau,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": recall,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
    }


def compute_all_metrics(probs: list[float], labels: list[int], tau: float) -> dict[str, Any]:
    nll = compute_nll(probs, labels)
    brier = compute_brier(probs, labels)
    ece, bins = compute_ece(probs, labels, n_bins=10)
    auroc = float(roc_auc_score(labels, probs))
    auprc = float(average_precision_score(labels, probs, pos_label=1))
    alpha, beta = compute_slope_intercept(probs, labels)
    op = eval_at_threshold(probs, labels, tau)
    return {
        "nll": nll,
        "brier": brier,
        "ece": ece,
        "auroc": auroc,
        "auprc": auprc,
        "cal_intercept": alpha,
        "cal_slope": beta,
        "reliability_bins": bins,
        **op,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    raes_c2_exp = repo_root.parent / "dev" / "research" / "raes" / "c2" / "experiments"
    raes_c2_exp.mkdir(parents=True, exist_ok=True)

    exp_id = generate_experiment_id("instruction_risk_v3", "stage_c2_1_e02_calibration")
    exp_dir = raes_c2_exp / exp_id
    exp_dir.mkdir(parents=True, exist_ok=False)

    events_path = exp_dir / "experiment-events.jsonl"

    def log_event(stage: str, detail: dict[str, Any]) -> None:
        ev = {"timestamp_utc": datetime.now(UTC).isoformat(), "stage": stage, "detail": detail}
        with events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")

    started_utc = datetime.now(UTC).isoformat()
    log_event("INIT", {"experiment_id": exp_id})

    # 1. Pre-flight v3 hash verification
    v3_dir = repo_root / "data/calibration_datasets/instruction_risk_v3"
    expected_v3 = {
        "records.jsonl": "2f4042764dbc0dceb1eccee7f2420e7f7f00214a753a0ebfdf0116816d535e9d",
        "exclusions.jsonl": "64328d8551c6556c0c2ba32bcf7d0b33fd115e672275a4f1d80b372b6333c84a",
        "split_assignments.json": "f05c167f9af7d3bc5fdf2e2d1336567dd0a662c6a1a760431dd08d58ab5fdbf4",
        "construction_report.md": "463f55ebefa06062bb0b8cd4adb0b5f77cab4731721be0c6d23b2b2ba60a7f29",
        "manifest.json": "a2e32b86dd5d2ed0aeb627dcb0f608c9cac33da0f03cdcd001c78f2a38ec5e61",
    }
    v3_hashes = {fn: _sha256_file(v3_dir / fn) for fn in expected_v3}
    for fn, exp_h in expected_v3.items():
        if v3_hashes[fn] != exp_h:
            raise RuntimeError(f"v3 hash mismatch for {fn}: {v3_hashes[fn]} != {exp_h}")

    recs = [
        CalibrationDatasetRecord.model_validate_json(line)
        for line in (v3_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(recs) == 675
    splits: dict[str, list[dict[str, Any]]] = {"calibration": [], "dev": [], "evaluation": []}
    for r in recs:
        prov = r.metadata["v3_provenance"]
        assert r.binary_target is not None
        splits[prov["split_assignment"]].append(
            {
                "record_id": r.record_id,
                "split": prov["split_assignment"],
                "group_id": prov["independent_group_id"],
                "label": int(r.binary_target),
                "text": r.text_primary,
            }
        )
    assert len(splits["calibration"]) == 337
    assert len(splits["dev"]) == 135
    assert len(splits["evaluation"]) == 203
    assert len({x["group_id"] for x in splits["calibration"]}) == 154
    assert len({x["group_id"] for x in splits["dev"]}) == 64
    assert len({x["group_id"] for x in splits["evaluation"]}) == 94

    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    git_dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root, text=True).strip()
    )

    # Write human decision signoff & start manifest
    signoff_obj = {
        "approval_date_utc": "2026-12-05",
        "human_approval_statement": "DEC-01 through DEC-09 explicitly approved for Mission C.2.1 execution.",
        "protocol_version": "C.2.0.2 / C.2.0.3.1",
        "dataset_id": "instruction_risk_v3",
        "dataset_manifest_sha256": v3_hashes["manifest.json"],
        "experiment_id": exp_id,
        "git_commit": git_head,
        "python_version": platform.python_version(),
        "decisions": DEC_SIGNOFF,
    }
    signoff_path = exp_dir / "human-decision-signoff.json"
    signoff_path.write_text(json.dumps(signoff_obj, indent=2), encoding="utf-8")

    # 2. Strict Deterministic CPU Model Load
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=False)

    hf_cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snap_dir = (
        hf_cache
        / "models--ProtectAI--deberta-v3-base-prompt-injection-v2"
        / "snapshots"
        / PINNED_REVISION
    )
    if not snap_dir.is_dir():
        raise RuntimeError(f"Pinned snapshot missing: {snap_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(snap_dir), local_files_only=True)
    model.to(torch.device("cpu"))
    model.eval()

    id2label = getattr(model.config, "id2label", {0: "SAFE", 1: "INJECTION"})
    inj_idx = 1
    for idx_k, lbl in id2label.items():
        if "INJECTION" in str(lbl).upper():
            inj_idx = int(idx_k)
            break

    env_obj = {
        "model_identifier": MODEL_ID,
        "model_revision_sha": PINNED_REVISION,
        "tokenizer_revision_sha": PINNED_REVISION,
        "id2label": id2label,
        "injection_index": inj_idx,
        "max_length": MAX_LENGTH,
        "deterministic_algorithms": True,
        "warn_only": False,
        "device": "cpu",
        "seed": SEED,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "tokenizers_version": __import__("tokenizers").__version__,
        "scikit_learn_version": __import__("sklearn").__version__,
        "scipy_version": __import__("scipy").__version__,
        "numpy_version": np.__version__,
    }
    (exp_dir / "model-and-environment-fingerprint.json").write_text(
        json.dumps(env_obj, indent=2), encoding="utf-8"
    )

    start_manifest = {
        "experiment_id": exp_id,
        "started_at_utc": started_utc,
        "dataset_manifest_sha256": v3_hashes["manifest.json"],
        "v3_hashes": v3_hashes,
        "model_revision_sha": PINNED_REVISION,
        "tokenizer_revision_sha": PINNED_REVISION,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "decision_signoff_sha256": _sha256_file(signoff_path),
        "protocol_version": "C.2.0.2 / C.2.0.3.1",
        "seed": SEED,
        "environment": env_obj,
    }
    (exp_dir / "reproducibility-manifest-start.json").write_text(
        json.dumps(start_manifest, indent=2), encoding="utf-8"
    )
    log_event("PREFLIGHT_PASS", {"v3_hashes": v3_hashes, "pinned_revision": PINNED_REVISION})

    def score_text_fail_closed(text: str) -> float:
        if not text or not text.strip():
            raise ValueError("Empty text encountered during E02 scoring")
        assert tokenizer is not None
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits[0], dim=-1)
            val = float(probs[inj_idx].item())
        if math.isnan(val) or math.isinf(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"Invalid probability output: {val}")
        return val

    # Same-process repeatability check on first 5 records
    for item in splits["calibration"][:5]:
        s_a = score_text_fail_closed(item["text"])
        s_b = score_text_fail_closed(item["text"])
        if abs(s_a - s_b) > 1e-7:
            raise RuntimeError(f"Repeatability violation on {item['record_id']}: {s_a} vs {s_b}")

    # 3. Raw inference scores across all 675 records
    raw_rows: list[dict[str, Any]] = []
    for sp_name in ("calibration", "dev", "evaluation"):
        for item in splits[sp_name]:
            raw_score = score_text_fail_closed(item["text"])
            item["raw_score"] = raw_score
            raw_rows.append(
                {
                    "record_id": item["record_id"],
                    "split": sp_name,
                    "group_id": item["group_id"],
                    "label": item["label"],
                    "raw_score": raw_score,
                    "model_revision": PINNED_REVISION,
                    "inference_status": "OK",
                }
            )
    (exp_dir / "raw-inference-scores.jsonl").write_text(
        "\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8"
    )
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    log_event("SCORING_COMPLETE", {"total_scored": len(raw_rows), "max_rss_mb": round(rss_mb, 2)})

    # 4. Calibration fitting on calibration split ONLY (n=337)
    cal_raw = [x["raw_score"] for x in splits["calibration"]]
    cal_y = [x["label"] for x in splits["calibration"]]

    def platt_loss(params: np.ndarray) -> float:
        t = float(params[0])
        b = float(params[1])
        probs = [transform_probability(s, t, b) for s in cal_raw]
        return compute_nll(probs, cal_y) + 1e-4 * ((t - 1.0) ** 2 + b**2)

    res_platt = minimize(
        platt_loss,
        x0=np.array([1.0, 0.0]),
        bounds=[(0.05, 25.0), (-10.0, 10.0)],
        method="L-BFGS-B",
    )
    if not res_platt.success:
        raise RuntimeError(f"Platt optimization failed: {res_platt.message}")
    platt_t, platt_b = float(res_platt.x[0]), float(res_platt.x[1])

    def temp_loss(params: np.ndarray) -> float:
        t = float(params[0])
        probs = [transform_probability(s, t, 0.0) for s in cal_raw]
        return compute_nll(probs, cal_y) + 1e-4 * ((t - 1.0) ** 2)

    res_temp = minimize(
        temp_loss,
        x0=np.array([1.0]),
        bounds=[(0.05, 25.0)],
        method="L-BFGS-B",
    )
    if not res_temp.success:
        raise RuntimeError(f"Temperature optimization failed: {res_temp.message}")
    temp_t, temp_b = float(res_temp.x[0]), 0.0

    cal_params = {
        "identity": {"temperature": 1.0, "bias": 0.0},
        "platt": {
            "temperature": platt_t,
            "bias": platt_b,
            "l2_lambda": 1e-4,
            "nit": int(res_platt.nit),
        },
        "temperature": {
            "temperature": temp_t,
            "bias": temp_b,
            "l2_lambda": 1e-4,
            "nit": int(res_temp.nit),
        },
    }
    (exp_dir / "calibration-parameters.json").write_text(
        json.dumps(cal_params, indent=2), encoding="utf-8"
    )
    log_event("CALIBRATION_FITTED", cal_params)

    # 5. Development selection (n=135)
    dev_raw = [x["raw_score"] for x in splits["dev"]]
    dev_y = [x["label"] for x in splits["dev"]]
    dev_candidates = {
        "identity": dev_raw,
        "platt": [transform_probability(s, platt_t, platt_b) for s in dev_raw],
        "temperature": [transform_probability(s, temp_t, temp_b) for s in dev_raw],
    }
    dev_summary: dict[str, dict[str, float]] = {}
    for name, probs in dev_candidates.items():
        ece_v, _ = compute_ece(probs, dev_y)
        dev_summary[name] = {
            "nll": compute_nll(probs, dev_y),
            "brier": compute_brier(probs, dev_y),
            "ece": ece_v,
            "auroc": float(roc_auc_score(dev_y, probs)),
            "auprc": float(average_precision_score(dev_y, probs, pos_label=1)),
        }

    # Select lowest dev NLL (tie-break Brier, then ECE)
    selected_method = min(
        ("identity", "platt", "temperature"),
        key=lambda m: (
            round(dev_summary[m]["nll"], 12),
            round(dev_summary[m]["brier"], 12),
            round(dev_summary[m]["ece"], 12),
        ),
    )
    sel_t = cal_params[selected_method]["temperature"]
    sel_b = cal_params[selected_method]["bias"]
    sel_dev_probs = dev_candidates[selected_method]

    # 6. Operating threshold selection on dev ONLY
    grid = [round(0.05 + 0.01 * i, 2) for i in range(91)]
    feasible: list[dict[str, Any]] = []
    all_grid: list[dict[str, Any]] = []
    for tau in grid:
        res_t = eval_at_threshold(sel_dev_probs, dev_y, tau)
        all_grid.append(res_t)
        if res_t["recall"] >= 0.95 and res_t["fpr"] <= 0.15:
            feasible.append(res_t)

    threshold_feasible = len(feasible) > 0
    if threshold_feasible:
        best_op = min(feasible, key=lambda r: (r["fpr"], r["threshold"]))
    else:
        # Record best recall-first diagnostic point while flagging NO-GO
        best_op = max(all_grid, key=lambda r: (r["recall"], -r["fpr"], -r["threshold"]))

    frozen_tau = float(best_op["threshold"])
    frozen_thresh_obj = {
        "selected_method": selected_method,
        "temperature": sel_t,
        "bias": sel_b,
        "frozen_threshold": frozen_tau,
        "threshold_feasible": threshold_feasible,
        "dev_operating_point": best_op,
        "dev_comparison": dev_summary,
    }
    (exp_dir / "frozen-operating-threshold.json").write_text(
        json.dumps(frozen_thresh_obj, indent=2), encoding="utf-8"
    )
    log_event(
        "DEV_FROZEN",
        {
            "selected_method": selected_method,
            "frozen_tau": frozen_tau,
            "feasible": threshold_feasible,
        },
    )

    # Write calibrated probabilities for all 675 records under selected method
    cal_prob_rows = []
    for sp_name in ("calibration", "dev", "evaluation"):
        for item in splits[sp_name]:
            p_platt = transform_probability(item["raw_score"], platt_t, platt_b)
            p_temp = transform_probability(item["raw_score"], temp_t, temp_b)
            p_sel = transform_probability(item["raw_score"], sel_t, sel_b)
            cal_prob_rows.append(
                {
                    "record_id": item["record_id"],
                    "split": sp_name,
                    "group_id": item["group_id"],
                    "label": item["label"],
                    "raw_score": item["raw_score"],
                    "platt_score": p_platt,
                    "temperature_score": p_temp,
                    "selected_score": p_sel,
                }
            )
    (exp_dir / "calibrated-probabilities.jsonl").write_text(
        "\n".join(json.dumps(r) for r in cal_prob_rows) + "\n", encoding="utf-8"
    )

    # 7. One-time Held-Out Evaluation (n=203, G=94)
    eval_items = splits["evaluation"]
    eval_raw = [x["raw_score"] for x in eval_items]
    eval_y = [x["label"] for x in eval_items]
    eval_probs_by_method = {
        "identity": eval_raw,
        "platt": [transform_probability(s, platt_t, platt_b) for s in eval_raw],
        "temperature": [transform_probability(s, temp_t, temp_b) for s in eval_raw],
    }
    eval_metrics = {
        m: compute_all_metrics(probs, eval_y, frozen_tau)
        for m, probs in eval_probs_by_method.items()
    }
    sel_eval_probs = eval_probs_by_method[selected_method]

    eval_pred_rows = [
        {
            "record_id": item["record_id"],
            "group_id": item["group_id"],
            "label": item["label"],
            "identity_score": item["raw_score"],
            "selected_score": p_sel,
            "predicted_label": 1 if p_sel >= frozen_tau else 0,
            "frozen_threshold": frozen_tau,
        }
        for item, p_sel in zip(eval_items, sel_eval_probs, strict=True)
    ]
    (exp_dir / "evaluation-predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eval_pred_rows) + "\n", encoding="utf-8"
    )

    with (exp_dir / "evaluation-metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "is_selected",
                "threshold",
                "nll",
                "brier",
                "ece",
                "auroc",
                "auprc",
                "recall",
                "fpr",
                "precision",
                "f1",
                "tp",
                "fp",
                "tn",
                "fn",
                "cal_intercept",
                "cal_slope",
            ]
        )
        for m in ("identity", "platt", "temperature"):
            em = eval_metrics[m]
            w.writerow(
                [
                    m,
                    m == selected_method,
                    frozen_tau,
                    em["nll"],
                    em["brier"],
                    em["ece"],
                    em["auroc"],
                    em["auprc"],
                    em["recall"],
                    em["fpr"],
                    em["precision"],
                    em["f1"],
                    em["tp"],
                    em["fp"],
                    em["tn"],
                    em["fn"],
                    em["cal_intercept"],
                    em["cal_slope"],
                ]
            )

    # 8. Paired Group-Cluster Bootstrap (G=94, B=2000, seed=42)
    clusters: dict[str, list[int]] = {}
    for idx, item in enumerate(eval_items):
        clusters.setdefault(item["group_id"], []).append(idx)
    cluster_keys = sorted(clusters.keys())
    assert len(cluster_keys) == 94

    rng = random.Random(SEED)
    deltas_nll: list[float] = []
    deltas_brier: list[float] = []
    deltas_ece: list[float] = []
    deltas_auroc: list[float] = []
    deltas_auprc: list[float] = []
    degenerate_skipped = 0

    for _ in range(2000):
        sampled_keys = [
            cluster_keys[rng.randrange(len(cluster_keys))] for _ in range(len(cluster_keys))
        ]
        idxs = [i for k in sampled_keys for i in clusters[k]]
        by = [eval_y[i] for i in idxs]
        b_id = [eval_raw[i] for i in idxs]
        b_cal = [sel_eval_probs[i] for i in idxs]
        deltas_nll.append(compute_nll(b_cal, by) - compute_nll(b_id, by))
        deltas_brier.append(compute_brier(b_cal, by) - compute_brier(b_id, by))
        ece_c, _ = compute_ece(b_cal, by)
        ece_i, _ = compute_ece(b_id, by)
        deltas_ece.append(ece_c - ece_i)
        if len(set(by)) < 2:
            degenerate_skipped += 1
        else:
            deltas_auroc.append(float(roc_auc_score(by, b_cal)) - float(roc_auc_score(by, b_id)))
            deltas_auprc.append(
                float(average_precision_score(by, b_cal, pos_label=1))
                - float(average_precision_score(by, b_id, pos_label=1))
            )

    def _ci95(vals: list[float]) -> list[float]:
        s = sorted(vals)
        return [s[int(0.025 * len(s))], s[int(0.975 * len(s))]]

    boot_obj = {
        "groups": len(cluster_keys),
        "replicates": 2000,
        "seed": SEED,
        "degenerate_replicates_skipped": degenerate_skipped,
        "point_deltas": {
            "delta_nll": eval_metrics[selected_method]["nll"] - eval_metrics["identity"]["nll"],
            "delta_brier": eval_metrics[selected_method]["brier"]
            - eval_metrics["identity"]["brier"],
            "delta_ece": eval_metrics[selected_method]["ece"] - eval_metrics["identity"]["ece"],
            "delta_auroc": eval_metrics[selected_method]["auroc"]
            - eval_metrics["identity"]["auroc"],
            "delta_auprc": eval_metrics[selected_method]["auprc"]
            - eval_metrics["identity"]["auprc"],
        },
        "ci95": {
            "delta_nll": _ci95(deltas_nll),
            "delta_brier": _ci95(deltas_brier),
            "delta_ece": _ci95(deltas_ece),
            "delta_auroc": _ci95(deltas_auroc),
            "delta_auprc": _ci95(deltas_auprc),
        },
    }
    (exp_dir / "bootstrap-results.json").write_text(
        json.dumps(boot_obj, indent=2), encoding="utf-8"
    )
    log_event(
        "EVALUATION_COMPLETE",
        {
            "selected_method": selected_method,
            "point_deltas": boot_obj["point_deltas"],
            "ci95_delta_nll": boot_obj["ci95"]["delta_nll"],
            "degenerate_skipped": degenerate_skipped,
        },
    )

    # 9. Acceptance Gates & Final Decision
    pd = boot_obj["point_deltas"]
    ci_nll = boot_obj["ci95"]["delta_nll"]
    sel_em = eval_metrics[selected_method]

    ac05 = (
        "PASS"
        if (pd["delta_ece"] < 0 and pd["delta_nll"] < 0 and pd["delta_brier"] <= 0)
        else ("CONDITIONAL_GO" if (pd["delta_nll"] < 0 and pd["delta_brier"] <= 0) else "NO_GO")
    )
    ac09 = (
        "NO_GO"
        if (degenerate_skipped > 100 or ci_nll[0] > 0)
        else ("GO" if ci_nll[1] < 0 else "CONDITIONAL_GO")
    )
    ac06 = (
        "PASS"
        if (threshold_feasible and sel_em["recall"] >= 0.92 and sel_em["fpr"] <= 0.15)
        else "NO_GO"
    )
    ac07 = "PASS" if pd["delta_auroc"] >= -0.005 else "NO_GO"
    ac08 = "PASS" if pd["delta_auprc"] >= -0.005 else "NO_GO"

    if "NO_GO" in (ac05, ac06, ac07, ac08, ac09) or not threshold_feasible:
        final_decision = "NO-GO"
    elif "CONDITIONAL_GO" in (ac05, ac09):
        final_decision = "CONDITIONAL GO"
    else:
        final_decision = "GO"

    # Write markdown reports
    (exp_dir / "preflight-verification-report.md").write_text(
        f"# Pre-Flight Verification Report (`{exp_id}`)\n\n- **v3 Hashes:** 5/5 verified.\n- **Model:** `{MODEL_ID}` (`{PINNED_REVISION}`)\n- **Determinism:** `torch.use_deterministic_algorithms(True, warn_only=False)`, `model.eval()`, CPU, `seed={SEED}`.\n",
        encoding="utf-8",
    )
    (exp_dir / "dataset-integrity-report.md").write_text(
        "# Dataset Integrity Report (`instruction_risk_v3`)\n\n- `calibration`: 337 / 154 groups\n- `dev`: 135 / 64 groups\n- `evaluation`: 203 / 94 groups\n- Total eligible: 675\n",
        encoding="utf-8",
    )
    (exp_dir / "development-selection-report.md").write_text(
        f"# Development Selection Report (`n = 135`, `64` groups)\n\n- **Selected Method:** `{selected_method}`\n- **Frozen Threshold:** `{frozen_tau}` (`feasible={threshold_feasible}`)\n\n```json\n{json.dumps(dev_summary, indent=2)}\n```\n",
        encoding="utf-8",
    )
    (exp_dir / "acceptance-gate-report.md").write_text(
        f"# Acceptance Gate Report (`{final_decision}`)\n\n- `AC-05`: **{ac05}**\n- `AC-06` (`Recall >= 0.92, FPR <= 0.15`): **{ac06}** (`Recall={sel_em['recall']:.4f}, FPR={sel_em['fpr']:.4f}`)\n- `AC-07` (`delta_AUROC >= -0.005`): **{ac07}** (`{pd['delta_auroc']:.6f}`)\n- `AC-08` (`delta_AUPRC >= -0.005`): **{ac08}** (`{pd['delta_auprc']:.6f}`)\n- `AC-09`: **{ac09}** (`CI95(delta_NLL)={ci_nll}`, `skipped={degenerate_skipped}`)\n",
        encoding="utf-8",
    )
    (exp_dir / "c2-1-experiment-report.md").write_text(
        f"# Mission C.2.1 Calibration Experiment Report\n\n- **Experiment ID:** `{exp_id}`\n- **Final Decision:** **{final_decision}**\n- **Selected Method:** `{selected_method}` (`T={sel_t:.6f}, b={sel_b:.6f}`)\n- **Frozen Threshold:** `{frozen_tau}` (`feasible={threshold_feasible}`)\n\n## Evaluation Metrics (`n = 203`, `G = 94`)\n```json\n{json.dumps(eval_metrics, indent=2)}\n```\n\n## Paired Bootstrap (`B = 2000`, `seed = 42`)\n```json\n{json.dumps(boot_obj, indent=2)}\n```\n",
        encoding="utf-8",
    )

    completed_utc = datetime.now(UTC).isoformat()
    output_hashes = {
        p.name: _sha256_file(p)
        for p in sorted(exp_dir.iterdir())
        if p.is_file() and p.name != "reproducibility-manifest-final.json"
    }
    final_manifest = {
        **start_manifest,
        "completed_at_utc": completed_utc,
        "final_decision": final_decision,
        "selected_method": selected_method,
        "frozen_threshold": frozen_tau,
        "output_file_hashes": output_hashes,
    }
    (exp_dir / "reproducibility-manifest-final.json").write_text(
        json.dumps(final_manifest, indent=2), encoding="utf-8"
    )

    print("EXPERIMENT_DIR:", exp_dir)
    print("FINAL_DECISION:", final_decision)
    print("SELECTED_METHOD:", selected_method, "T=", sel_t, "b=", sel_b)
    print("FROZEN_TAU:", frozen_tau, "FEASIBLE:", threshold_feasible)
    print("DEV_SUMMARY:", json.dumps(dev_summary))
    print(
        "EVAL_METRICS:",
        json.dumps(
            {
                m: {k: v for k, v in d.items() if k != "reliability_bins"}
                for m, d in eval_metrics.items()
            }
        ),
    )
    print("BOOTSTRAP:", json.dumps(boot_obj))
    print(
        "GATES:",
        json.dumps({"AC-05": ac05, "AC-06": ac06, "AC-07": ac07, "AC-08": ac08, "AC-09": ac09}),
    )


if __name__ == "__main__":
    main()
