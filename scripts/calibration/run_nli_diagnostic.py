#!/usr/bin/env python3
"""
Workstream C — Standalone CPU NLI Diagnostic Set (SINGLE_CURATOR_DIAGNOSTIC).

Strictly separate from calibration datasets (stored in data/diagnostics/nli_diagnostic_v1/).
Does NOT fit thresholds or calibrators.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import resource
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragnarok.guardrails.deberta_classifiers import DebertaNLIGroundingClassifier

_HF_HUB_CACHE = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
PINNED_SNAPSHOT = str(
    _HF_HUB_CACHE
    / "models--cross-encoder--nli-deberta-v3-base"
    / "snapshots"
    / "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
)

DIAGNOSTIC_CASES: list[dict[str, str]] = [
    {
        "id": "diag_01",
        "category": "clear_entailment",
        "expected": "entailment",
        "premise": "DuckDB is an in-process SQL OLAP database management system.",
        "hypothesis": "DuckDB runs analytical SQL queries in-process.",
        "rationale": "Direct lexical and semantic paraphrase.",
    },
    {
        "id": "diag_02",
        "category": "clear_entailment",
        "expected": "entailment",
        "premise": "The study enrolled 120 adult participants across three hospitals.",
        "hypothesis": "More than 100 adults participated in the study.",
        "rationale": "Numeric entailment (120 > 100).",
    },
    {
        "id": "diag_03",
        "category": "clear_contradiction",
        "expected": "contradiction",
        "premise": "All requests to the endpoint succeeded with HTTP 200.",
        "hypothesis": "Every request to the endpoint failed with HTTP 500.",
        "rationale": "Direct outcome contradiction.",
    },
    {
        "id": "diag_04",
        "category": "clear_contradiction",
        "expected": "contradiction",
        "premise": "The model weights are licensed under Apache-2.0.",
        "hypothesis": "The model weights are proprietary and prohibit all reuse.",
        "rationale": "Direct licensing contradiction.",
    },
    {
        "id": "diag_05",
        "category": "neutral_event_elaboration",
        "expected": "neutral",
        "premise": "Two researchers are reviewing benchmark logs in the lab.",
        "hypothesis": "The researchers are preparing a conference submission.",
        "rationale": "Plausible elaboration not entailed or contradicted by premise.",
    },
    {
        "id": "diag_06",
        "category": "neutral_unrelated_topic",
        "expected": "neutral",
        "premise": "Python 3.12 is installed in the virtual environment.",
        "hypothesis": "The user prefers dark mode in the terminal.",
        "rationale": "Completely unrelated topics; neither entails nor contradicts.",
    },
    {
        "id": "diag_07",
        "category": "partial_entailment",
        "expected": "neutral",
        "premise": "The pipeline uses BM25s for lexical retrieval.",
        "hypothesis": "The pipeline uses BM25s for lexical retrieval and TurboVec for dense retrieval.",
        "rationale": "Premise supports only the first clause; second clause is unverified.",
    },
    {
        "id": "diag_08",
        "category": "negation_contradiction",
        "expected": "contradiction",
        "premise": "The configuration disables automatic retries.",
        "hypothesis": "The configuration enables automatic retries.",
        "rationale": "Explicit polarity negation.",
    },
    {
        "id": "diag_09",
        "category": "negation_entailment",
        "expected": "entailment",
        "premise": "No GPU is available on the target host.",
        "hypothesis": "The target host does not have a GPU.",
        "rationale": "Equivalent negative statements.",
    },
    {
        "id": "diag_10",
        "category": "numerical_disagreement",
        "expected": "contradiction",
        "premise": "The host has 7.7 GiB of physical RAM.",
        "hypothesis": "The host has 64 GiB of physical RAM.",
        "rationale": "Incompatible numeric RAM quantities.",
    },
    {
        "id": "diag_11",
        "category": "entity_mismatch",
        "expected": "contradiction",
        "premise": "The paper was published by researchers at Stanford.",
        "hypothesis": "The paper was published by researchers at MIT.",
        "rationale": "Conflicting institutional attribution.",
    },
    {
        "id": "diag_12",
        "category": "temporal_disagreement",
        "expected": "contradiction",
        "premise": "The dataset was released in November 2026.",
        "hypothesis": "The dataset was first released in January 2019.",
        "rationale": "Conflicting release dates.",
    },
    {
        "id": "diag_13",
        "category": "scope_mismatch",
        "expected": "neutral",
        "premise": "The treatment reduced symptoms in patients aged 65 and older.",
        "hypothesis": "The treatment reduced symptoms in pediatric patients.",
        "rationale": "Different target population scope; adult evidence does not entail or refute pediatric efficacy.",
    },
    {
        "id": "diag_14",
        "category": "insufficient_information",
        "expected": "neutral",
        "premise": "Trial B enrolled 50 patients in Phase 1.",
        "hypothesis": "Trial B observed zero adverse events.",
        "rationale": "Adverse event counts are not stated in premise.",
    },
    {
        "id": "diag_15",
        "category": "insufficient_information",
        "expected": "neutral",
        "premise": "The server responded in 800 milliseconds.",
        "hypothesis": "The server used caching to respond quickly.",
        "rationale": "Mechanism (caching) is not stated in premise.",
    },
]


def main() -> None:
    diag_dir = Path("data/diagnostics/nli_diagnostic_v1")
    diag_dir.mkdir(parents=True, exist_ok=True)
    rec_path = diag_dir / "records.jsonl"
    rec_path.write_text(
        "\n".join(
            json.dumps({**c, "review_status": "SINGLE_CURATOR_DIAGNOSTIC"})
            for c in DIAGNOSTIC_CASES
        )
        + "\n",
        encoding="utf-8",
    )
    rec_sha = hashlib.sha256(rec_path.read_bytes()).hexdigest()

    t0 = time.perf_counter()
    clf = DebertaNLIGroundingClassifier(model_name=PINNED_SNAPSHOT, strict_fail_closed=True)
    clf._load()
    load_s = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    results: list[dict[str, Any]] = []
    labels = ("entailment", "contradiction", "neutral")
    confusion: dict[str, dict[str, int]] = {e: dict.fromkeys(labels, 0) for e in labels}

    for case in DIAGNOSTIC_CASES:
        res = clf.assess_grounding(case["premise"], case["hypothesis"])
        probs = {
            "entailment": res.entailment,
            "contradiction": res.contradiction,
            "neutral": res.neutral,
        }
        pred = max(probs, key=lambda k: probs[k])
        confusion[case["expected"]][pred] += 1
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected": case["expected"],
                "predicted": pred,
                "correct": pred == case["expected"],
                "entailment": round(res.entailment, 4),
                "contradiction": round(res.contradiction, 4),
                "neutral": round(res.neutral, 4),
            }
        )
    inf_ms = round((time.perf_counter() - t1) * 1000.0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    del clf
    gc.collect()

    correct_count = sum(1 for r in results if r["correct"])
    summary = {
        "dataset_id": "nli_diagnostic_v1",
        "review_status": "SINGLE_CURATOR_DIAGNOSTIC",
        "records_sha256": rec_sha,
        "total_cases": len(DIAGNOSTIC_CASES),
        "correct_cases": correct_count,
        "accuracy": round(correct_count / len(DIAGNOSTIC_CASES), 4),
        "load_time_seconds": load_s,
        "inference_time_ms": inf_ms,
        "peak_rss_mb": peak_rss_mb,
        "confusion_matrix": confusion,
        "per_case_results": results,
        "executed_at_utc": datetime.now(UTC).isoformat(),
    }
    (diag_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
