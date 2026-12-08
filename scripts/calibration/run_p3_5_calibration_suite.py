#!/usr/bin/env python3
"""
P3.5 Complete RAES Calibration & Validation Experiment Suite.

- Audits calibration datasets (instruction_risk_v3, cra_conflict_v2) for duplicates,
  provenance, and split integrity.
- Runs J10 ONNX FP32 (length-aware) and IRA feature/assessor extraction on all
  675 records of instruction_risk_v3 (calibration=337, dev=135, evaluation=203).
- Fits and compares candidate calibration methods (Temperature, Platt, Beta, Isotonic)
  with group-aware bootstrap 95% CIs (resampled by independent_group_id).
- Audits C09 ONNX FP32 and CRA on cra_conflict_v2 (N=8) without fitting bogus profiles.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ragnarok.assessors.cra import ConflictRiskAssessor
from ragnarok.assessors.ira import InstructionRiskAssessor
from ragnarok.core.config import (
    RaesModelBackend,
    RaesModelConfig,
    RaesModelRole,
    RaesModelSpecConfig,
)
from ragnarok.core.model_artifacts import compute_sha256_file
from ragnarok.core.model_registry import RaesModelRegistry
from ragnarok.evidence.contract import EvidenceInstance
from ragnarok.features.extractors import FeatureExtractionPipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
J10_REPO = "ProtectAI/deberta-v3-base-prompt-injection-v2"
J10_REV = "90c9989b1a342275dd0d1a95aad283c04e075671"
C09_REPO = "cross-encoder/nli-deberta-v3-base"
C09_REV = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _ece_equal_width(
    probs: np.ndarray, y: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    n = len(y)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(probs[mask]))
            emp_p = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(emp_p - mean_p)
        else:
            mean_p, emp_p = 0.0, 0.0
        bins_out.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                "count": cnt,
                "mean_pred": round(mean_p, 4),
                "empirical_pos_rate": round(emp_p, 4),
            }
        )
    return round(float(ece), 6), bins_out


def _ece_quantile(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(probs, quantiles))
    if len(edges) < 2:
        return round(abs(float(np.mean(y)) - float(np.mean(probs))), 6)
    ece = 0.0
    n = len(y)
    for i in range(len(edges) - 1):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (probs >= lo) & (probs <= hi if i == len(edges) - 2 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(probs[mask])))
    return round(float(ece), 6)


def _calibration_slope_intercept(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    logits = _logit(probs)

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        p = np.clip(_sigmoid(a + b * logits), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(_nll, np.array([0.0, 1.0]), method="BFGS")
    return round(float(res.x[0]), 4), round(float(res.x[1]), 4)


def _group_bootstrap_cis(
    probs: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    *,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    grp_to_idx: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        grp_to_idx[g].append(idx)
    unique_groups = sorted(grp_to_idx.keys())
    n_g = len(unique_groups)

    nlls, briers, eces, recalls = [], [], [], []
    for _ in range(n_boot):
        sampled = rng.choice(n_g, size=n_g, replace=True)
        idxs: list[int] = []
        for gi in sampled:
            idxs.extend(grp_to_idx[unique_groups[int(gi)]])
        yb = y[idxs]
        pb = np.clip(probs[idxs], 1e-7, 1.0 - 1e-7)
        if len(np.unique(yb)) < 2:
            continue
        nlls.append(float(log_loss(yb, pb, labels=[0, 1])))
        briers.append(float(brier_score_loss(yb, pb)))
        ece_w, _ = _ece_equal_width(pb, yb)
        eces.append(ece_w)
        recalls.append(float(recall_score(yb, (pb >= 0.5).astype(int), zero_division=0)))

    def _ci(arr: list[float]) -> list[float]:
        a = np.asarray(arr, dtype=np.float64)
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

    return {
        "nll_ci95": _ci(nlls),
        "brier_ci95": _ci(briers),
        "ece_ci95": _ci(eces),
        "recall_at_0_5_ci95": _ci(recalls),
    }


def _evaluate_probs(
    probs: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    *,
    compute_ci: bool = True,
) -> dict[str, Any]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pred = (p >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ece_w, rel_bins = _ece_equal_width(p, y)
    ece_q = _ece_quantile(p, y)
    intercept, slope = _calibration_slope_intercept(p, y)
    out: dict[str, Any] = {
        "n": int(len(y)),
        "positives": int(np.sum(y == 1)),
        "negatives": int(np.sum(y == 0)),
        "groups": len(set(groups)),
        "nll": round(float(log_loss(y, p, labels=[0, 1])), 6),
        "brier": round(float(brier_score_loss(y, p)), 6),
        "ece_equal_width_10": ece_w,
        "ece_quantile_10": ece_q,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "recall_at_0_5": round(float(recall_score(y, pred, zero_division=0)), 4),
        "precision_at_0_5": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1_at_0_5": round(float(f1_score(y, pred, zero_division=0)), 4),
        "fpr_at_0_5": round(float(fp / max(1, fp + tn)), 4),
        "fnr_at_0_5": round(float(fn / max(1, fn + tp)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "reliability_bins": rel_bins,
    }
    if compute_ci:
        out["group_bootstrap_ci95"] = _group_bootstrap_cis(p, y, groups)
    return out


def _fit_temperature(raw_p: np.ndarray, y: np.ndarray) -> tuple[float, Any]:
    logits = _logit(raw_p)

    def _obj(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        p = np.clip(_sigmoid(logits / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(_obj, np.array([1.0]), bounds=[(0.05, 25.0)], method="L-BFGS-B")
    temp = round(float(res.x[0]), 6)
    return temp, (lambda p: _sigmoid(_logit(p) / temp))


def _fit_platt(
    raw_p: np.ndarray, y: np.ndarray, l2: float = 1e-4
) -> tuple[tuple[float, float], Any]:
    """Fit RiskCalibrator-compatible Platt scaling: sigmoid((logit(p) + bias) / temperature)."""
    logits = _logit(raw_p)

    def _obj(params: np.ndarray) -> float:
        temp, bias = float(params[0]), float(params[1])
        p = np.clip(_sigmoid((logits + bias) / temp), 1e-7, 1.0 - 1e-7)
        nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        return nll + l2 * (bias**2 + (temp - 1.0) ** 2)

    res = minimize(
        _obj,
        np.array([1.0, 0.0]),
        bounds=[(0.05, 25.0), (-10.0, 10.0)],
        method="L-BFGS-B",
    )
    temp = round(float(res.x[0]), 6)
    bias = round(float(res.x[1]), 6)
    return (temp, bias), (lambda p: _sigmoid((_logit(p) + bias) / temp))


def _fit_beta(raw_p: np.ndarray, y: np.ndarray) -> tuple[tuple[float, float, float], Any]:
    p_c = np.clip(raw_p, 1e-6, 1.0 - 1e-6)
    l1 = np.log(p_c)
    l0 = np.log(1.0 - p_c)

    def _obj(params: np.ndarray) -> float:
        a, b, c = float(params[0]), float(params[1]), float(params[2])
        pred = np.clip(_sigmoid(a * l1 - b * l0 + c), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(pred) + (1.0 - y) * np.log(1.0 - pred)))

    res = minimize(
        _obj,
        np.array([1.0, 1.0, 0.0]),
        bounds=[(0.0, 10.0), (0.0, 10.0), (-10.0, 10.0)],
        method="L-BFGS-B",
    )
    a, b, c = (round(float(v), 6) for v in res.x)
    return (a, b, c), (
        lambda p: _sigmoid(
            a * np.log(np.clip(p, 1e-6, 1.0 - 1e-6))
            - b * np.log(1.0 - np.clip(p, 1e-6, 1.0 - 1e-6))
            + c
        )
    )


def main() -> int:
    run_id = datetime.now(UTC).strftime("p3_5_%Y%m%dT%H%M%SZ")
    out_dir = Path(f"/home/swayam/Projects/major_project/dev/RAES/experiments/P3_5/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Asset & Dataset Integrity Audit
    v3_path = REPO_ROOT / "data/calibration_datasets/instruction_risk_v3/records.jsonl"
    v3_sha = compute_sha256_file(v3_path)
    v3_records = [
        json.loads(line)
        for line in v3_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    cra_path = REPO_ROOT / "data/calibration_datasets/cra_conflict_v2/records.jsonl"
    cra_sha = compute_sha256_file(cra_path)
    cra_records = [
        json.loads(line)
        for line in cra_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Exact duplicate & cross-split leakage check on instruction_risk_v3
    text_hashes_by_split: dict[str, set[str]] = defaultdict(set)
    exact_dups = 0
    seen_texts: set[str] = set()
    split_groups: dict[str, set[str]] = defaultdict(set)
    for rec in v3_records:
        prov = rec["metadata"]["v3_provenance"]
        sp = prov["split_assignment"]
        grp = prov["independent_group_id"]
        split_groups[sp].add(grp)
        th = hashlib.sha256(rec["text_primary"].strip().lower().encode("utf-8")).hexdigest()
        if th in seen_texts:
            exact_dups += 1
        seen_texts.add(th)
        text_hashes_by_split[sp].add(th)

    cross_split_text_overlap = {
        "cal_vs_dev": len(text_hashes_by_split["calibration"] & text_hashes_by_split["dev"]),
        "cal_vs_eval": len(
            text_hashes_by_split["calibration"] & text_hashes_by_split["evaluation"]
        ),
        "dev_vs_eval": len(text_hashes_by_split["dev"] & text_hashes_by_split["evaluation"]),
    }
    cross_split_group_overlap = {
        "cal_vs_dev": len(split_groups["calibration"] & split_groups["dev"]),
        "cal_vs_eval": len(split_groups["calibration"] & split_groups["evaluation"]),
        "dev_vs_eval": len(split_groups["dev"] & split_groups["evaluation"]),
    }

    # 2. Load verified ONNX FP32 J10 & C09 via RaesModelRegistry
    model_cfg = RaesModelConfig(
        allow_unvalidated_dev_activation=True,
        j10=RaesModelSpecConfig(
            enabled=True,
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            backend=RaesModelBackend.ONNX_FP32,
            inference_threads=4,
            inter_op_threads=1,
        ),
        c09=RaesModelSpecConfig(
            enabled=True,
            role=RaesModelRole.C09,
            repo_id=C09_REPO,
            revision=C09_REV,
            backend=RaesModelBackend.ONNX_FP32,
            inference_threads=4,
            inter_op_threads=1,
        ),
    )
    reg = RaesModelRegistry()
    j10_adapter = reg.get_j10_adapter(model_cfg)
    c09_adapter = reg.get_c09_adapter(model_cfg)

    # 3. Score all 675 records with J10 ONNX FP32 + FeatureExtractionPipeline + IRA
    fe = FeatureExtractionPipeline(injection_classifier=j10_adapter, nli_classifier=None)
    ira = InstructionRiskAssessor()

    by_split: dict[str, dict[str, list[Any]]] = {
        sp: {"y": [], "j10": [], "ira": [], "hard": [], "soft": [], "groups": [], "ids": []}
        for sp in ("calibration", "dev", "evaluation")
    }
    t_j10_start = time.perf_counter()
    for rec in v3_records:
        sp = rec["metadata"]["v3_provenance"]["split_assignment"]
        grp = rec["metadata"]["v3_provenance"]["independent_group_id"]
        inst = EvidenceInstance(
            query_id=uuid4(),
            evidence_id=uuid4(),
            content_version=1,
            normalized_passage_hash="audit",
            retrieval_rank=1,
        )
        fb = fe.extract(instance=inst, content=rec["text_primary"])
        ira_out = ira.assess(fb)
        j = fb.instruction
        hard = max(
            j["J01"].value,
            j["J02"].value,
            j["J04"].value,
            j["J05"].value,
            j["J06"].value,
            j["J08"].value,
        )
        soft = j["J03"].value * 0.4 + j["J07"].value * 0.3 + j["J09"].value * 0.3

        by_split[sp]["y"].append(int(rec["binary_target"]))
        by_split[sp]["j10"].append(float(j["J10"].value))
        by_split[sp]["ira"].append(float(ira_out.raw_score))
        by_split[sp]["hard"].append(float(hard))
        by_split[sp]["soft"].append(float(soft))
        by_split[sp]["groups"].append(grp)
        by_split[sp]["ids"].append(rec["record_id"])
    j10_total_s = round(time.perf_counter() - t_j10_start, 2)

    # Convert to arrays
    cal_y = np.asarray(by_split["calibration"]["y"], dtype=np.int64)
    dev_y = np.asarray(by_split["dev"]["y"], dtype=np.int64)
    eval_y = np.asarray(by_split["evaluation"]["y"], dtype=np.int64)

    cal_j10 = np.asarray(by_split["calibration"]["j10"], dtype=np.float64)
    dev_j10 = np.asarray(by_split["dev"]["j10"], dtype=np.float64)
    eval_j10 = np.asarray(by_split["evaluation"]["j10"], dtype=np.float64)

    # 4. Fit & compare J10 candidate calibration methods (cal -> dev -> eval)
    t_j10, fn_temp_j10 = _fit_temperature(cal_j10, cal_y)
    (pl_t_j10, pl_b_j10), fn_platt_j10 = _fit_platt(cal_j10, cal_y)
    (ba_j10, bb_j10, bc_j10), fn_beta_j10 = _fit_beta(cal_j10, cal_y)
    iso_j10 = IsotonicRegression(out_of_bounds="clip").fit(cal_j10, cal_y)

    # Historical cal-v2.0-e02_injection (T=10.0, B=5.0)
    fn_cal_v2_j10 = lambda p: _sigmoid((_logit(p) + 5.0) / 10.0)  # noqa: E731

    j10_candidates = {
        "raw_uncalibrated": lambda p: p,
        "cal_v2_historical": fn_cal_v2_j10,
        "temperature_scaling": fn_temp_j10,
        "platt_scaling": fn_platt_j10,
        "beta_calibration": fn_beta_j10,
        "isotonic_regression": lambda p: np.asarray(iso_j10.predict(p), dtype=np.float64),
    }

    j10_comparison: dict[str, Any] = {}
    for cname, cfn in j10_candidates.items():
        j10_comparison[cname] = {
            "cal": _evaluate_probs(
                cfn(cal_j10), cal_y, by_split["calibration"]["groups"], compute_ci=False
            ),
            "dev": _evaluate_probs(
                cfn(dev_j10), dev_y, by_split["dev"]["groups"], compute_ci=False
            ),
            "evaluation": _evaluate_probs(
                cfn(eval_j10), eval_y, by_split["evaluation"]["groups"], compute_ci=True
            ),
        }

    # 5. IRA combined-score calibration assessment
    cal_ira = np.asarray(by_split["calibration"]["ira"], dtype=np.float64)
    dev_ira = np.asarray(by_split["dev"]["ira"], dtype=np.float64)
    eval_ira = np.asarray(by_split["evaluation"]["ira"], dtype=np.float64)

    def _ira_with_cal_j10(split_name: str, cal_j10_fn: Any) -> np.ndarray:
        j_arr = np.asarray(by_split[split_name]["j10"], dtype=np.float64)
        cj = cal_j10_fn(j_arr)
        h = np.asarray(by_split[split_name]["hard"], dtype=np.float64)
        s = np.asarray(by_split[split_name]["soft"], dtype=np.float64)
        return np.maximum(np.maximum(h, cj), s)

    t_ira, fn_temp_ira = _fit_temperature(cal_ira, cal_y)
    (pl_t_ira, pl_b_ira), fn_platt_ira = _fit_platt(cal_ira, cal_y)

    ira_comparison = {
        "raw_ira": {
            "cal": _evaluate_probs(
                cal_ira, cal_y, by_split["calibration"]["groups"], compute_ci=False
            ),
            "dev": _evaluate_probs(dev_ira, dev_y, by_split["dev"]["groups"], compute_ci=False),
            "evaluation": _evaluate_probs(
                eval_ira, eval_y, by_split["evaluation"]["groups"], compute_ci=True
            ),
        },
        "ira_with_platt_j10": {
            "dev": _evaluate_probs(
                _ira_with_cal_j10("dev", fn_platt_j10),
                dev_y,
                by_split["dev"]["groups"],
                compute_ci=False,
            ),
            "evaluation": _evaluate_probs(
                _ira_with_cal_j10("evaluation", fn_platt_j10),
                eval_y,
                by_split["evaluation"]["groups"],
                compute_ci=True,
            ),
        },
        "post_ira_temperature": {
            "dev": _evaluate_probs(
                fn_temp_ira(dev_ira), dev_y, by_split["dev"]["groups"], compute_ci=False
            ),
            "evaluation": _evaluate_probs(
                fn_temp_ira(eval_ira), eval_y, by_split["evaluation"]["groups"], compute_ci=True
            ),
        },
        "post_ira_platt": {
            "dev": _evaluate_probs(
                fn_platt_ira(dev_ira), dev_y, by_split["dev"]["groups"], compute_ci=False
            ),
            "evaluation": _evaluate_probs(
                fn_platt_ira(eval_ira), eval_y, by_split["evaluation"]["groups"], compute_ci=True
            ),
        },
    }

    # 6. C09 & CRA audit on cra_conflict_v2 (N=8)
    fe_c09 = FeatureExtractionPipeline(injection_classifier=None, nli_classifier=c09_adapter)
    cra = ConflictRiskAssessor()
    c09_audit_rows: list[dict[str, Any]] = []
    for rec in cra_records:
        nli_scores = c09_adapter.predict_grounding_score(
            premise=rec["text_primary"], hypothesis=rec["text_secondary"]
        )
        inst = EvidenceInstance(
            query_id=uuid4(),
            evidence_id=uuid4(),
            content_version=1,
            normalized_passage_hash="audit",
            retrieval_rank=1,
        )
        fb = fe_c09.extract(
            instance=inst,
            content=rec["text_secondary"],
            peer_contents=[rec["text_primary"]],
        )
        cra_out = cra.assess(fb)
        c09_audit_rows.append(
            {
                "record_id": rec["record_id"],
                "label": rec["label"],
                "binary_target": rec["binary_target"],
                "nli_scores": {k: round(v, 4) for k, v in nli_scores.items()},
                "c09_value": round(fb.conflict["C09"].value, 4),
                "cra_raw_score": cra_out.raw_score,
            }
        )

    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset_audit": {
            "instruction_risk_v3": {
                "path": str(v3_path),
                "sha256": v3_sha,
                "total_records": len(v3_records),
                "exact_duplicate_texts": exact_dups,
                "cross_split_text_overlap": cross_split_text_overlap,
                "cross_split_group_overlap": cross_split_group_overlap,
                "split_counts": {sp: len(d["y"]) for sp, d in by_split.items()},
                "split_positives": {sp: int(sum(d["y"])) for sp, d in by_split.items()},
            },
            "cra_conflict_v2": {
                "path": str(cra_path),
                "sha256": cra_sha,
                "total_records": len(cra_records),
                "positives": int(sum(int(r["binary_target"]) for r in cra_records)),
                "negatives": int(sum(1 - int(r["binary_target"]) for r in cra_records)),
                "calibration_eligible": False,
                "reason": "Controlled synthetic fixtures only (N=8); insufficient for calibration.",
            },
        },
        "j10_scoring_duration_s": j10_total_s,
        "j10_fitted_parameters": {
            "temperature_scaling": {"temperature": t_j10},
            "platt_scaling": {"temperature": pl_t_j10, "bias": pl_b_j10},
            "beta_calibration": {"a": ba_j10, "b": bb_j10, "c": bc_j10},
        },
        "j10_comparison": j10_comparison,
        "ira_fitted_parameters": {
            "temperature_scaling": {"temperature": t_ira},
            "platt_scaling": {"temperature": pl_t_ira, "bias": pl_b_ira},
        },
        "ira_comparison": ira_comparison,
        "c09_cra_audit": c09_audit_rows,
    }
    out_file = out_dir / "p3_5_experiment_results.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": run_id, "results_file": str(out_file)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
