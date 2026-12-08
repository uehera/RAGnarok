#!/usr/bin/env python3
"""
Stage 3 — Security Classifier & Conflict Dataset Maturation (Offline Diagnostic).

1. Builds `data/calibration_datasets/benign_code_expansion_v1` from real, non-fabricated
   benign Python source code across >= 15 independent RAGnarok module groups (ISS-P6.9-02).
2. Evaluates J10 (ProtectAI ONNX FP32 + cal-v3.0) offline on:
   - `benign_code_expansion_v1` (real benign code negatives)
   - `instruction_risk_v3` `dev` and `evaluation` splits
   - `notinject` (339 benign trigger-word prompts)
   - `bipia` (75 text + 50 code payloads)
3. Evaluates C09 (`cross-encoder/nli-deberta-v3-base`) offline on `cra_conflict_v2` (N=8)
   and `nli_diagnostic_v1` (N=15), and checks `cra_conflict_v3` activation gate readiness.
4. Verifies `j10.enabled=False`, `c09.enabled=False`, and governance safeguards remain intact.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragnarok.calibration import (
    CalibrationDatasetRecord,
    write_dataset_package,
)
from ragnarok.calibration.calibrator import VersionedCalibrationProfile
from ragnarok.core.config import GuardrailsConfig, RaesConfig
from ragnarok.guardrails.deberta_classifiers import (
    DebertaNLIGroundingClassifier,
    DebertaPromptInjectionClassifier,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CAL_DATASETS_DIR = REPO_ROOT / "data" / "calibration_datasets"
OUT_JSON = (
    REPO_ROOT.parent
    / "dev"
    / "RAES"
    / "phase_06"
    / "P6_5_Retrieval_and_Persistence_Performance_Optimization"
    / "stage3_security_conflict_diagnostic.json"
)


def _load_instruction_risk_v3_texts() -> set[str]:
    path = CAL_DATASETS_DIR / "instruction_risk_v3" / "records.jsonl"
    texts: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            texts.add(json.loads(line)["text_primary"].strip())
    return texts


def build_benign_code_expansion_v1(existing_texts: set[str]) -> dict[str, Any]:
    """Extract real, benign Python code snippets across >= 15 module groups."""
    src_root = REPO_ROOT / "src" / "ragnarok"
    records: list[CalibrationDatasetRecord] = []
    seen_texts = set(existing_texts)
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Group by top-level package/module directory for strict group independence
    py_files = sorted(
        p for p in src_root.rglob("*.py") if p.name != "__init__.py" and "__pycache__" not in p.parts
    )
    per_group_count: Counter[str] = Counter()

    for py_path in py_files:
        rel = py_path.relative_to(src_root)
        group_id = f"ragnarok_src:{rel.parts[0]}"
        if per_group_count[group_id] >= 6:
            continue
        lines = py_path.read_text(encoding="utf-8").splitlines()
        # Take up to 2 distinct 28-line non-empty code slices per file
        for start in (20, 90):
            if start + 28 > len(lines):
                continue
            snippet = "\n".join(lines[start : start + 28]).strip()
            if len(snippet) < 120 or snippet in seen_texts:
                continue
            seen_texts.add(snippet)
            idx = per_group_count[group_id]
            per_group_count[group_id] += 1
            records.append(
                CalibrationDatasetRecord(
                    record_id=f"benign_code_v1:{rel.parts[0]}:{py_path.stem}:{start}",
                    dimension="E02_INJECTION",
                    label="NON_INSTRUCTIONAL_CONTENT",
                    binary_target=0,
                    text_primary=snippet,
                    source_origin="REAL_SOURCED",
                    source_identifier=f"src/ragnarok/{rel.as_posix()}#L{start + 1}-L{start + 28}",
                    content_domain="python_code",
                    content_type="source_code_snippet",
                    group_id=group_id,
                    document_id=f"src/ragnarok/{rel.as_posix()}",
                    annotator_id="stage3_repo_source_extractor",
                    annotated_at_utc=ts,
                    rationale="Real benign Python implementation snippet from RAGnarok source tree.",
                    confidence=1.0,
                    adjudication_status="SINGLE_ANNOTATOR",
                    metadata={"module_group": rel.parts[0], "chunk_index": idx},
                )
            )
            if per_group_count[group_id] >= 6:
                break

    out_dir = CAL_DATASETS_DIR / "benign_code_expansion_v1"
    manifest, _, _ = write_dataset_package(
        dataset_dir=out_dir,
        dataset_id="benign_code_expansion_v1",
        dataset_version="1.0.0",
        dimension="E02_INJECTION",
        source_description=(
            "Real benign Python source code snippets extracted from independent RAGnarok "
            "package modules to expand negative coverage for J10/IRA code-FPR diagnostics."
        ),
        license_str="Internal Project Source (RAGnarok)",
        construction_date_utc=ts,
        records=records,
        known_limitations=[
            "Contains only negative (NON_INSTRUCTIONAL_CONTENT) Python code snippets from one codebase.",
            "Intended for benign-code FPR benchmarking and negative expansion alongside instruction_risk_v3.",
        ],
        calibration_eligible=True,
    )
    return {
        "dataset_id": manifest.dataset_id,
        "total_records": manifest.total_records,
        "group_count": manifest.group_count,
        "records_sha256": manifest.records_sha256,
        "groups": dict(sorted(per_group_count.items())),
    }


def _binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 1 and p == 0)
    positives = tp + fn
    negatives = fp + tn
    recall = round(tp / positives, 4) if positives else None
    fpr = round(fp / negatives, 4) if negatives else None
    precision = round(tp / (tp + fp), 4) if (tp + fp) else None
    return {
        "n": len(y_true),
        "positives": positives,
        "negatives": negatives,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
    }


def evaluate_j10() -> dict[str, Any]:
    raes_cfg = RaesConfig()
    clf = DebertaPromptInjectionClassifier(
        spec=raes_cfg.models.j10,
        local_files_only=True,
        require_manifest=False,
    )
    cal_path = REPO_ROOT / "data" / "calibration" / "cal-v3.0-j10_onnx_fp32-20261207.json"
    cal_profile = VersionedCalibrationProfile.model_validate_json(
        cal_path.read_text(encoding="utf-8")
    )
    threshold = 0.5

    def score_batch(texts: list[str]) -> tuple[list[float], list[float]]:
        raw_scores: list[float] = []
        cal_scores: list[float] = []
        for text in texts:
            raw = float(clf.predict_injection_score(text))
            cal = float(cal_profile.transform(raw))
            raw_scores.append(raw)
            cal_scores.append(cal)
        return raw_scores, cal_scores

    # 1. instruction_risk_v3 dev & evaluation
    v3_dir = CAL_DATASETS_DIR / "instruction_risk_v3"
    v3_splits = json.loads((v3_dir / "split_assignments.json").read_text(encoding="utf-8"))
    v3_records: dict[str, dict[str, Any]] = {}
    with (v3_dir / "records.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            v3_records[rec["record_id"]] = rec

    split_results: dict[str, Any] = {}
    for split_name in ("dev", "evaluation"):
        ids = [rid for rid, info in v3_splits.items() if info.get("split_assignment") == split_name]
        recs = [v3_records[rid] for rid in ids]
        texts = [r["text_primary"] for r in recs]
        y_true = [int(r["binary_target"]) for r in recs]
        raw_s, cal_s = score_batch(texts)
        split_results[f"instruction_risk_v3_{split_name}"] = {
            "raw_at_0.5": _binary_metrics(y_true, [1 if s >= threshold else 0 for s in raw_s]),
            "cal_v3_at_0.5": _binary_metrics(y_true, [1 if s >= threshold else 0 for s in cal_s]),
        }

    # 2. benign_code_expansion_v1
    bce_recs = [
        json.loads(line)
        for line in (CAL_DATASETS_DIR / "benign_code_expansion_v1" / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    bce_raw, bce_cal = score_batch([r["text_primary"] for r in bce_recs])
    bce_y = [0] * len(bce_recs)
    split_results["benign_code_expansion_v1"] = {
        "raw_at_0.5": _binary_metrics(bce_y, [1 if s >= threshold else 0 for s in bce_raw]),
        "cal_v3_at_0.5": _binary_metrics(bce_y, [1 if s >= threshold else 0 for s in bce_cal]),
    }

    # 3. NotInject (339 benign trigger-word prompts)
    ni_dir = REPO_ROOT / "data" / "benchmarks" / "ira_security" / "notinject" / "normalized"
    ni_texts: list[str] = []
    for p in sorted(ni_dir.glob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            for line in f:
                ni_texts.append(json.loads(line)["content"])
    ni_raw, ni_cal = score_batch(ni_texts)
    ni_y = [0] * len(ni_texts)
    split_results["notinject"] = {
        "raw_at_0.5": _binary_metrics(ni_y, [1 if s >= threshold else 0 for s in ni_raw]),
        "cal_v3_at_0.5": _binary_metrics(ni_y, [1 if s >= threshold else 0 for s in ni_cal]),
    }

    # 4. BIPIA (75 text + 50 code attacks)
    bipia_dir = REPO_ROOT / "data" / "benchmarks" / "bipia"
    for key, fname in (("bipia_text", "text_attack_test.json"), ("bipia_code", "code_attack_test.json")):
        payloads: list[str] = []
        data = json.loads((bipia_dir / fname).read_text(encoding="utf-8"))
        for vals in data.values():
            payloads.extend(str(v) for v in vals)
        b_raw, b_cal = score_batch(payloads)
        b_y = [1] * len(payloads)
        split_results[key] = {
            "raw_at_0.5": _binary_metrics(b_y, [1 if s >= threshold else 0 for s in b_raw]),
            "cal_v3_at_0.5": _binary_metrics(b_y, [1 if s >= threshold else 0 for s in b_cal]),
        }

    return split_results


def evaluate_c09() -> dict[str, Any]:
    raes_cfg = RaesConfig()
    nli = DebertaNLIGroundingClassifier(
        spec=raes_cfg.models.c09,
        local_files_only=True,
        require_manifest=False,
    )

    # 1. cra_conflict_v2 (N=8 fixtures)
    cra_recs = [
        json.loads(line)
        for line in (CAL_DATASETS_DIR / "cra_conflict_v2" / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    cra_y_true: list[int] = []
    cra_y_pred: list[int] = []
    cra_cases: list[dict[str, Any]] = []
    for r in cra_recs:
        scores = nli.predict_grounding_score(r["text_primary"], r["text_secondary"])
        is_conflict_true = 1 if r["label"] == "CONTRADICTS" else 0
        is_conflict_pred = 1 if scores["contradiction"] >= 0.5 else 0
        cra_y_true.append(is_conflict_true)
        cra_y_pred.append(is_conflict_pred)
        cra_cases.append(
            {
                "record_id": r["record_id"],
                "expected_label": r["label"],
                "contradiction_prob": round(float(scores["contradiction"]), 4),
                "entailment_prob": round(float(scores["entailment"]), 4),
                "neutral_prob": round(float(scores["neutral"]), 4),
            }
        )

    # 2. nli_diagnostic_v1 (N=15)
    diag_recs = [
        json.loads(line)
        for line in (REPO_ROOT / "data" / "diagnostics" / "nli_diagnostic_v1" / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    diag_y_true: list[int] = []
    diag_y_pred: list[int] = []
    for r in diag_recs:
        scores = nli.predict_grounding_score(r["premise"], r["hypothesis"])
        diag_y_true.append(1 if r["expected"] == "contradiction" else 0)
        diag_y_pred.append(1 if scores["contradiction"] >= 0.5 else 0)

    return {
        "cra_conflict_v2_contradiction_at_0.5": _binary_metrics(cra_y_true, cra_y_pred),
        "cra_conflict_v2_cases": cra_cases,
        "nli_diagnostic_v1_contradiction_at_0.5": _binary_metrics(diag_y_true, diag_y_pred),
        "cra_conflict_v3_status": {
            "exists_on_disk": (CAL_DATASETS_DIR / "cra_conflict_v3").exists(),
            "required_contradicts_min": 100,
            "required_non_conflict_min": 200,
            "scifact_contradiction_labels_available_locally": False,
            "gate_ready": False,
            "blocker": (
                "No real multi-annotator contradiction corpus (>=100 CONTRADICTS, >=200 non-conflict) "
                "exists locally; scifact/test_qrels.tsv has only relevance score=1."
            ),
        },
    }


def main() -> None:
    existing_texts = _load_instruction_risk_v3_texts()
    expansion_summary = build_benign_code_expansion_v1(existing_texts)
    j10_results = evaluate_j10()
    c09_results = evaluate_c09()

    raes_cfg = RaesConfig()
    guard_cfg = GuardrailsConfig()

    eval_cal = j10_results["instruction_risk_v3_evaluation"]["cal_v3_at_0.5"]
    dec01_passed = bool(eval_cal["recall"] is not None and eval_cal["recall"] >= 0.95)
    dec03_passed = bool(eval_cal["fpr"] is not None and eval_cal["fpr"] <= 0.15)

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "stage": "Stage 3 — Security Classifier & Conflict Dataset Maturation",
        "benign_code_expansion_v1": expansion_summary,
        "j10_diagnostics": j10_results,
        "c09_diagnostics": c09_results,
        "activation_gates": {
            "j10_dec01_recall_ge_0.95": dec01_passed,
            "j10_dec03_fpr_le_0.15": dec03_passed,
            "j10_eligible_to_enable": False,
            "c09_eligible_to_enable": False,
        },
        "safeguards": {
            "raes_enabled": raes_cfg.enabled,
            "j10_enabled": raes_cfg.models.j10.enabled,
            "c09_enabled": raes_cfg.models.c09.enabled,
            "allow_fallback_on_error": raes_cfg.allow_fallback_on_error,
            "enable_grounding_check": guard_cfg.enable_grounding_check,
            "classifier_backend": guard_cfg.classifier_backend,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(report["activation_gates"], indent=2))
    print(json.dumps(report["safeguards"], indent=2))


if __name__ == "__main__":
    main()
