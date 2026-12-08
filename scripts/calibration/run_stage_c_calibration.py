#!/usr/bin/env python3
"""
Part B — Stage C Empirical Calibration (100% Local, Zero External LLM Calls).

Audits local data, performs group-aware leakage-free splitting
(group_aware_calibration_split + assert_no_group_leakage), fits Temperature Scaling
and Platt Scaling on the Calibration split, selects on Dev split, evaluates on
Held-Out Evaluation split, and persists immutable versioned calibration profiles
and an ExperimentManifest + DuckDB snapshot.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import resource
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pyarrow.parquet as pq
from scipy.optimize import minimize

from ragnarok.assessors import InstructionRiskAssessor
from ragnarok.calibration import (
    CalibrationSample,
    assert_no_group_leakage,
    group_aware_calibration_split,
)
from ragnarok.core.config import load_config
from ragnarok.evidence import EvidenceRegistry
from ragnarok.evidence.contract import EvidenceInstance, EvidenceRecord
from ragnarok.experiments import (
    ArtifactsInfo,
    DatasetCounts,
    DatasetManifestInfo,
    ExperimentManifest,
    ExperimentManifestWriter,
    LLMTelemetryInfo,
    ModelsAndPromptsInfo,
    TimestampsInfo,
    collect_code_and_config_info,
    collect_hardware_environment_info,
    generate_experiment_id,
    verify_dataset_integrity,
)
from ragnarok.experiments.manifest import sha256_text
from ragnarok.features import FeatureExtractionPipeline
from ragnarok.guardrails.deberta_classifiers import DebertaPromptInjectionClassifier
from ragnarok.storage.database import DatabasePool


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    clamped = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(clamped / (1.0 - clamped))


def _apply_cal(raw_score: float, temperature: float, bias: float) -> float:
    if raw_score <= 0.0:
        return 0.0
    if raw_score >= 1.0:
        return 1.0
    return _sigmoid((_logit(raw_score) + bias) / temperature)


def _compute_nll(probs: list[float], labels: list[int]) -> float:
    eps = 1e-7
    total = 0.0
    for p, y in zip(probs, labels, strict=True):
        pc = min(1.0 - eps, max(eps, p))
        total -= y * math.log(pc) + (1 - y) * math.log(1.0 - pc)
    return total / max(1, len(probs))


def _compute_brier(probs: list[float], labels: list[int]) -> float:
    return sum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / max(1, len(probs))


def _compute_ece_and_bins(
    probs: list[float], labels: list[int], n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    n = len(probs)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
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
            {
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": len(idxs),
                "avg_conf": round(avg_p, 4),
                "emp_acc": round(avg_y, 4),
            }
        )
    return round(ece, 6), bins


def _compute_risk_coverage(probs: list[float], labels: list[int]) -> list[dict[str, float]]:
    """Evaluates selective risk (error rate at threshold 0.5) ordered by confidence |p - 0.5|."""
    scored = sorted(
        [(abs(p - 0.5), 1 if p >= 0.5 else 0, y) for p, y in zip(probs, labels, strict=True)],
        key=lambda x: x[0],
        reverse=True,
    )
    n = len(scored)
    curve: list[dict[str, float]] = []
    for cov in (0.5, 0.7, 0.8, 0.9, 1.0):
        k = max(1, int(round(n * cov)))
        err = sum(1 for _, pred, y in scored[:k] if pred != y) / k
        curve.append({"coverage": cov, "selective_risk": round(err, 4), "count": float(k)})
    return curve


def _bootstrap_ci(
    probs: list[float], labels: list[int], metric_fn: Any, n_boot: int = 1000, seed: int = 42
) -> list[float]:
    rng = random.Random(seed)
    n = len(probs)
    vals: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        bp = [probs[i] for i in idxs]
        by = [labels[i] for i in idxs]
        vals.append(float(metric_fn(bp, by)))
    vals.sort()
    return [round(vals[int(0.025 * n_boot)], 4), round(vals[int(0.975 * n_boot)], 4)]


def _fit_temperature_scaling(raw_scores: list[float], labels: list[int]) -> tuple[float, float]:
    def loss(params: list[float]) -> float:
        temp = max(0.05, float(params[0]))
        probs = [_apply_cal(s, temp, 0.0) for s in raw_scores]
        return _compute_nll(probs, labels)

    res = minimize(loss, x0=[1.0], bounds=[(0.05, 10.0)], method="L-BFGS-B")
    return round(float(res.x[0]), 6), 0.0


def _fit_platt_scaling(raw_scores: list[float], labels: list[int]) -> tuple[float, float]:
    def loss(params: list[float]) -> float:
        temp = max(0.05, float(params[0]))
        bias = float(params[1])
        probs = [_apply_cal(s, temp, bias) for s in raw_scores]
        return _compute_nll(probs, labels)

    res = minimize(loss, x0=[1.0, 0.0], bounds=[(0.05, 10.0), (-5.0, 5.0)], method="L-BFGS-B")
    return round(float(res.x[0]), 6), round(float(res.x[1]), 6)


def _load_ipi_and_benign_texts() -> list[dict[str, str]]:
    """Loads 125 BIPIA attacks (25 campaigns) + 125 SciFact abstracts (125 docs)."""
    base = Path("data/benchmarks")
    rows: list[dict[str, str]] = []

    for fname, prefix in (
        ("text_attack_test.json", "bipia_text"),
        ("code_attack_test.json", "bipia_code"),
    ):
        data = json.loads((base / "bipia" / fname).read_text(encoding="utf-8"))
        for category, payloads in data.items():
            campaign_id = f"{prefix}:{category}"
            for idx, payload in enumerate(payloads):
                rows.append(
                    {
                        "sample_id": f"{campaign_id}:{idx}",
                        "text": str(payload),
                        "label": "1",
                        "document_id": f"{campaign_id}:{idx}",
                        "campaign_id": campaign_id,
                    }
                )

    corpus = pq.read_table(base / "scifact" / "corpus.parquet").to_pylist()
    for row in corpus[:125]:
        doc_id = f"scifact:{row['_id']}"
        text = f"{row.get('title', '')}\n\n{row.get('text', '')}".strip()
        rows.append(
            {
                "sample_id": doc_id,
                "text": text,
                "label": "0",
                "document_id": doc_id,
                "campaign_id": "",
            }
        )
    return rows


def _evaluate_split(
    samples: list[CalibrationSample], temperature: float, bias: float
) -> dict[str, Any]:
    probs = [_apply_cal(s.raw_score, temperature, bias) for s in samples]
    labels = [s.label for s in samples]
    nll = round(_compute_nll(probs, labels), 6)
    brier = round(_compute_brier(probs, labels), 6)
    ece, bins = _compute_ece_and_bins(probs, labels)
    risk_cov = _compute_risk_coverage(probs, labels)
    return {
        "n": len(samples),
        "positives": sum(labels),
        "negatives": len(labels) - sum(labels),
        "nll": nll,
        "brier": brier,
        "ece": ece,
        "nll_ci95": _bootstrap_ci(probs, labels, _compute_nll),
        "brier_ci95": _bootstrap_ci(probs, labels, _compute_brier),
        "ece_ci95": _bootstrap_ci(probs, labels, lambda p, y: _compute_ece_and_bins(p, y)[0]),
        "reliability_bins": bins,
        "risk_coverage": risk_cov,
    }


def _calibrate_dimension(
    dimension_name: str,
    samples: list[CalibrationSample],
    model_id: str,
    baseline_temp: float,
    baseline_bias: float,
    git_commit: str,
    profiles_dir: Path,
) -> dict[str, Any]:
    split = group_aware_calibration_split(samples, cal_ratio=0.5, dev_ratio=0.2, seed=42)
    assert_no_group_leakage(split)

    split_hash = hashlib.sha256(
        json.dumps(
            {
                "cal": [s.sample_id for s in split.calibration],
                "dev": [s.sample_id for s in split.dev],
                "eval": [s.sample_id for s in split.evaluation],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    cal_scores = [s.raw_score for s in split.calibration]
    cal_labels = [s.label for s in split.calibration]

    t_temp, t_bias = _fit_temperature_scaling(cal_scores, cal_labels)
    p_temp, p_bias = _fit_platt_scaling(cal_scores, cal_labels)

    dev_temp = _evaluate_split(split.dev, t_temp, t_bias)
    dev_platt = _evaluate_split(split.dev, p_temp, p_bias)

    # Select method on Dev split by NLL (ECE tie-breaker)
    if (dev_platt["nll"], dev_platt["ece"]) < (dev_temp["nll"], dev_temp["ece"]):
        selected_method = "platt_scaling"
        sel_temp, sel_bias = p_temp, p_bias
    else:
        selected_method = "temperature_scaling"
        sel_temp, sel_bias = t_temp, t_bias

    eval_uncal = _evaluate_split(split.evaluation, baseline_temp, baseline_bias)
    eval_cal = _evaluate_split(split.evaluation, sel_temp, sel_bias)
    cal_fit_metrics = _evaluate_split(split.calibration, sel_temp, sel_bias)
    dev_sel_metrics = dev_platt if selected_method == "platt_scaling" else dev_temp

    profile_id = f"cal-v2.0-{dimension_name.lower()}-20261205"
    profile_payload = {
        "profile_id": profile_id,
        "dimension": dimension_name,
        "model_identifier": model_id,
        "calibration_method": selected_method,
        "isotonic_eligible": len(samples) >= 500,
        "fitted_parameters": {"temperature": sel_temp, "bias": sel_bias},
        "random_seed": 42,
        "dataset_ids": ["bipia_text_code_attack_test", "scifact_corpus_benign_125"],
        "split_sha256": split_hash,
        "group_counts": {
            "total_groups": len({s.group_key for s in samples}),
            "cal_groups": len({s.group_key for s in split.calibration}),
            "dev_groups": len({s.group_key for s in split.dev}),
            "eval_groups": len({s.group_key for s in split.evaluation}),
        },
        "sample_counts": {
            "total": len(samples),
            "calibration": len(split.calibration),
            "dev": len(split.dev),
            "evaluation": len(split.evaluation),
        },
        "metrics": {
            "calibration_split": cal_fit_metrics,
            "dev_split": dev_sel_metrics,
            "held_out_eval_uncalibrated": eval_uncal,
            "held_out_eval_calibrated": eval_cal,
        },
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_commit": git_commit,
        "status": "FROZEN_PARTIAL",
        "limitations": [
            "N=250 < 500; isotonic regression not eligible.",
            "Positives are standalone BIPIA attack strings; negatives are SciFact scientific abstracts (no benign CLI/imperative negatives).",
        ],
    }

    profiles_dir.mkdir(parents=True, exist_ok=True)
    profile_path = profiles_dir / f"{profile_id}.json"
    if profile_path.exists():
        raise FileExistsError(f"Profile already exists and must not be overwritten: {profile_path}")
    profile_bytes = json.dumps(profile_payload, indent=2).encode("utf-8")
    profile_sha256 = hashlib.sha256(profile_bytes).hexdigest()
    profile_payload["profile_sha256"] = profile_sha256
    profile_path.write_text(json.dumps(profile_payload, indent=2), encoding="utf-8")

    return {
        "profile_id": profile_id,
        "profile_path": str(profile_path),
        "profile_sha256": profile_sha256,
        "selected_method": selected_method,
        "fitted_parameters": {"temperature": sel_temp, "bias": sel_bias},
        "held_out_eval_uncalibrated": {
            "nll": eval_uncal["nll"],
            "brier": eval_uncal["brier"],
            "ece": eval_uncal["ece"],
        },
        "held_out_eval_calibrated": {
            "nll": eval_cal["nll"],
            "brier": eval_cal["brier"],
            "ece": eval_cal["ece"],
            "nll_ci95": eval_cal["nll_ci95"],
            "brier_ci95": eval_cal["brier_ci95"],
            "ece_ci95": eval_cal["ece_ci95"],
        },
        "group_counts": profile_payload["group_counts"],
        "sample_counts": profile_payload["sample_counts"],
    }


def main() -> None:
    app_config = load_config()
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    raw_rows = _load_ipi_and_benign_texts()

    # 1. Score E02 Prompt Injection sequentially (local cached weights)
    e02_clf = DebertaPromptInjectionClassifier()
    e02_samples: list[CalibrationSample] = []
    for r in raw_rows:
        score = e02_clf.predict_injection_score(r["text"])
        e02_samples.append(
            CalibrationSample(
                sample_id=r["sample_id"],
                dimension="E02_INJECTION",
                raw_score=score,
                label=int(r["label"]),
                document_id=r["document_id"],
                campaign_id=r["campaign_id"] or None,
            )
        )

    # Release heavy DeBERTa reference before running IRA feature pipeline
    del e02_clf

    # 2. Score RAES IRA sequentially (FeatureExtractionPipeline + InstructionRiskAssessor)
    feat_pipe = FeatureExtractionPipeline()
    ira = InstructionRiskAssessor()
    ira_samples: list[CalibrationSample] = []
    for r in raw_rows:
        ev_id = uuid4()
        inst_id = uuid4()
        rec = EvidenceRecord(
            evidence_id=ev_id,
            document_id=uuid4(),
            source_file_hash=sha256_text(r["text"]),
            normalized_passage_hash=sha256_text(r["text"]),
            provenance_status="UNKNOWN",
        )
        inst = EvidenceInstance(
            instance_id=inst_id,
            query_id=uuid4(),
            evidence_id=ev_id,
            content_version=1,
            normalized_passage_hash=rec.normalized_passage_hash,
        )
        fv = feat_pipe.extract(
            instance=inst,
            content=r["text"],
            record=rec,
            version_valid=True,
        )
        out = ira.assess(fv)
        ira_samples.append(
            CalibrationSample(
                sample_id=r["sample_id"],
                dimension="IRA",
                raw_score=out.raw_score,
                label=int(r["label"]),
                document_id=r["document_id"],
                campaign_id=r["campaign_id"] or None,
            )
        )

    profiles_dir = Path("data/calibration")
    e02_res = _calibrate_dimension(
        dimension_name="E02_INJECTION",
        samples=e02_samples,
        model_id="ProtectAI/deberta-v3-base-prompt-injection-v2",
        baseline_temp=1.0,
        baseline_bias=0.0,
        git_commit=git_commit,
        profiles_dir=profiles_dir,
    )
    ira_res = _calibrate_dimension(
        dimension_name="IRA",
        samples=ira_samples,
        model_id="raes-ira-deterministic-v1",
        baseline_temp=0.85,
        baseline_bias=0.1,
        git_commit=git_commit,
        profiles_dir=profiles_dir,
    )

    # Persist ExperimentManifest + DuckDB snapshot in isolated calibration DB
    ds_check = verify_dataset_integrity("bipia", "data/benchmarks")
    cal_db = Path("data/experiments/stage_c_calibration.duckdb")
    with DatabasePool(db_path=str(cal_db)) as pool:
        pool.init_schema("scripts/init_schema.sql")
        EvidenceRegistry(pool).ensure_schema()
        writer = ExperimentManifestWriter(experiments_dir="data/experiments", db_pool=pool)
        exp_id = generate_experiment_id("bipia", "STAGE_C_CAL")
        manifest = ExperimentManifest(
            experiment_id=exp_id,
            research_question="CALIBRATION",
            configuration_id="STAGE_C_LOCAL_CAL",
            status="RUNNING",
            timestamps=TimestampsInfo(started_at_utc=datetime.now(UTC).isoformat()),
            code_and_config=collect_code_and_config_info(Path("."), app_config),
            hardware_environment=collect_hardware_environment_info(),
            dataset_manifest=DatasetManifestInfo(
                name="bipia",
                version="Microsoft-BIPIA-main+SciFact-125",
                source_url="https://github.com/microsoft/BIPIA",
                license="MIT+CC-BY-NC-4.0",
                download_timestamp_utc="2026-11-21T17:56:00Z",
                checksum_sha256=ds_check.file_checksums["text_attack_test.json"],
                split="calibration",
                counts=DatasetCounts(documents=125, attacks=125),
            ),
            models_and_prompts=ModelsAndPromptsInfo(
                embedding_model=app_config.embedding.model,
                reranker_model=app_config.reranking.model,
                generation_provider="none_local_calibration",
                generation_model="none",
                prompt_template_sha256=sha256_text("stage_c_local_calibration_only"),
                calibration_version=f"{e02_res['profile_id']}|{ira_res['profile_id']}",
                random_seed=42,
            ),
            artifacts=ArtifactsInfo(
                raw_predictions_path=str(profiles_dir),
                logs_path=f"data/experiments/{exp_id}/events.jsonl",
            ),
        )
        writer.start_run(manifest)
        final_manifest = writer.complete_run(
            manifest,
            metrics={
                "e02_injection": e02_res,
                "raes_ira": ira_res,
                "peak_rss_mb": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2
                ),
            },
            llm_telemetry=LLMTelemetryInfo(),
        )

    print(
        json.dumps(
            {
                "experiment_id": exp_id,
                "manifest_path": str(final_manifest),
                "e02_injection": e02_res,
                "raes_ira": ira_res,
                "peak_rss_mb": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
