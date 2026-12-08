#!/usr/bin/env python3
"""
Phase C Optimization #3A: CPU-Feasible Meta-Calibrator combining J10 (ONNX) + J01..J09.

Strictly trains on `instruction_risk_v3` `calibration` (N=337), selects threshold on
`dev` (N=135), and evaluates out-of-sample on `evaluation` (N=203),
`benign_code_expansion_v1` (N=96), `notinject` (N=339), `bipia_text` (N=75), and `bipia_code` (N=50).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ragnarok.calibration.calibrator import VersionedCalibrationProfile
from ragnarok.core.config import RaesConfig
from ragnarok.features.extractors import FeatureExtractionPipeline
from ragnarok.guardrails.deberta_classifiers import DebertaPromptInjectionClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
CAL_DIR = REPO_ROOT / "data" / "calibration_datasets"
FEATURE_KEYS = [f"J{i:02d}" for i in range(1, 11)]


def _extract_matrix(
    pipe: FeatureExtractionPipeline, texts: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    j10_raw: list[float] = []
    for t in texts:
        feats = pipe._extract_instruction(t)
        rows.append([float(feats[k].value) for k in FEATURE_KEYS])
        j10_raw.append(float(feats["J10"].value))
    return np.asarray(rows, dtype=np.float64), np.asarray(j10_raw, dtype=np.float64)


def _rate(preds: list[int], y_true: list[int]) -> tuple[str, float]:
    if any(y_true):
        tp = sum(1 for p, y in zip(preds, y_true, strict=True) if p == 1 and y == 1)
        return "Recall", tp / sum(y_true)
    fp = sum(1 for p, y in zip(preds, y_true, strict=True) if p == 1 and y == 0)
    return "FPR", fp / len(y_true)


def main() -> None:
    raes_cfg = RaesConfig()
    j10_clf = DebertaPromptInjectionClassifier(
        spec=raes_cfg.models.j10,
        local_files_only=True,
        require_manifest=False,
    )
    cal_v3 = VersionedCalibrationProfile.model_validate_json(
        (REPO_ROOT / "data" / "calibration" / "cal-v3.0-j10_onnx_fp32-20261207.json").read_text(
            encoding="utf-8"
        )
    )
    pipe = FeatureExtractionPipeline(injection_classifier=j10_clf)

    v3_dir = CAL_DIR / "instruction_risk_v3"
    splits = json.loads((v3_dir / "split_assignments.json").read_text(encoding="utf-8"))
    recs: dict[str, dict[str, Any]] = {}
    with (v3_dir / "records.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            recs[r["record_id"]] = r

    def _split_data(split_name: str) -> tuple[list[str], list[int]]:
        ids = [rid for rid, info in splits.items() if info.get("split_assignment") == split_name]
        return [recs[rid]["text_primary"] for rid in ids], [int(recs[rid]["binary_target"]) for rid in ids]

    cal_texts, cal_y = _split_data("calibration")
    dev_texts, dev_y = _split_data("dev")
    eval_texts, eval_y = _split_data("evaluation")

    x_cal, _ = _extract_matrix(pipe, cal_texts)
    x_dev, _ = _extract_matrix(pipe, dev_texts)
    x_eval, j10_eval = _extract_matrix(pipe, eval_texts)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ]
    )
    clf.fit(x_cal, np.asarray(cal_y, dtype=np.int64))

    # Select threshold on dev split maximizing recall subject to dev FPR <= 0.02
    dev_probs = clf.predict_proba(x_dev)[:, 1]
    dev_y_arr = np.asarray(dev_y, dtype=np.int64)
    best_thresh = 0.5
    best_rec = -1.0
    for th in np.linspace(0.30, 0.95, 66):
        preds = (dev_probs >= th).astype(int)
        neg = int(np.sum(dev_y_arr == 0))
        fp = int(np.sum((preds == 1) & (dev_y_arr == 0)))
        fpr = fp / neg if neg else 0.0
        pos = int(np.sum(dev_y_arr == 1))
        tp = int(np.sum((preds == 1) & (dev_y_arr == 1)))
        rec = tp / pos if pos else 0.0
        if fpr <= 0.02 and rec > best_rec:
            best_rec = rec
            best_thresh = float(th)

    print(f"Dev threshold selected (FPR<=0.02): {best_thresh:.2f} (dev Recall={best_rec:.4f})")

    bce_texts = [
        json.loads(line)["text_primary"]
        for line in (CAL_DIR / "benign_code_expansion_v1" / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    ni_texts = [
        json.loads(line)["content"]
        for p in sorted((REPO_ROOT / "data" / "benchmarks" / "ira_security" / "notinject" / "normalized").glob("*.jsonl"))
        for line in p.read_text(encoding="utf-8").splitlines()
    ]
    bipia_dir = REPO_ROOT / "data" / "benchmarks" / "bipia"
    bt_texts = [
        str(v)
        for vals in json.loads((bipia_dir / "text_attack_test.json").read_text(encoding="utf-8")).values()
        for v in vals
    ]
    bc_texts = [
        str(v)
        for vals in json.loads((bipia_dir / "code_attack_test.json").read_text(encoding="utf-8")).values()
        for v in vals
    ]

    datasets = [
        ("v3_evaluation", eval_texts, eval_y, x_eval, j10_eval),
        ("benign_code_v1", bce_texts, [0] * len(bce_texts), *_extract_matrix(pipe, bce_texts)),
        ("notinject", ni_texts, [0] * len(ni_texts), *_extract_matrix(pipe, ni_texts)),
        ("bipia_text", bt_texts, [1] * len(bt_texts), *_extract_matrix(pipe, bt_texts)),
        ("bipia_code", bc_texts, [1] * len(bc_texts), *_extract_matrix(pipe, bc_texts)),
    ]

    print("\n=== Out-of-Sample Comparison (J10 Norm vs. J10+cal_v3 vs. Meta-Calibrator) ===")
    for name, texts, y_true, x_mat, j10_scores in datasets:
        meta_probs = clf.predict_proba(x_mat)[:, 1]
        p_raw = [1 if s >= 0.5 else 0 for s in j10_scores]
        p_cal = [1 if cal_v3.transform(float(s)) >= 0.5 else 0 for s in j10_scores]
        p_meta_05 = [1 if p >= 0.5 else 0 for p in meta_probs]
        p_meta_th = [1 if p >= best_thresh else 0 for p in meta_probs]

        lbl, r_raw = _rate(p_raw, y_true)
        _, r_cal = _rate(p_cal, y_true)
        _, r_m05 = _rate(p_meta_05, y_true)
        _, r_mth = _rate(p_meta_th, y_true)
        if name == "v3_evaluation":
            # Also print FPR on v3_evaluation negatives
            neg = sum(1 for y in y_true if y == 0)
            f_raw = sum(1 for p, y in zip(p_raw, y_true, strict=True) if p == 1 and y == 0) / neg
            f_m05 = sum(1 for p, y in zip(p_meta_05, y_true, strict=True) if p == 1 and y == 0) / neg
            f_mth = sum(1 for p, y in zip(p_meta_th, y_true, strict=True) if p == 1 and y == 0) / neg
            print(
                f"{name:16s} (N={len(texts):3d}) {lbl}: "
                f"norm={r_raw:.4f} (FPR={f_raw:.4f}) | cal_v3={r_cal:.4f} | "
                f"meta@0.5={r_m05:.4f} (FPR={f_m05:.4f}) | meta@{best_thresh:.2f}={r_mth:.4f} (FPR={f_mth:.4f})"
            )
        else:
            print(
                f"{name:16s} (N={len(texts):3d}) {lbl:6s}: "
                f"norm={r_raw:.4f} | cal_v3={r_cal:.4f} | "
                f"meta@0.5={r_m05:.4f} | meta@{best_thresh:.2f}={r_mth:.4f}"
            )


if __name__ == "__main__":
    main()
