#!/usr/bin/env python3
"""
Controlled NLI Model Acquisition & Verification (Gates E & F).

Downloads ONLY the pinned revision of cross-encoder/nli-deberta-v3-base
(6c749ce3425cd33b46d187e45b92bbf96ee12ec7) and ONLY required inference files,
verifies upstream Git LFS SHA-256 checksums and byte sizes, runs a 3-pair
CPU-only smoke test, and writes data/calibration/nli_model_acquisition_manifest.json.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import resource
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from ragnarok.guardrails.deberta_classifiers import DebertaNLIGroundingClassifier

REPO_ID = "cross-encoder/nli-deberta-v3-base"
PINNED_REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
REQUIRED_FILES = [
    "config.json",
    "model.safetensors",
    "spm.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    api_url = f"https://huggingface.co/api/models/{REPO_ID}/revision/{PINNED_REVISION}?blobs=true"
    with urllib.request.urlopen(api_url, timeout=20) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    if meta.get("sha") != PINNED_REVISION:
        raise RuntimeError(f"Revision mismatch: expected {PINNED_REVISION}, got {meta.get('sha')}")

    siblings = {s["rfilename"]: s for s in meta.get("siblings", [])}
    file_inventory: list[dict[str, Any]] = []
    local_dir: Path | None = None

    # Gate E: Download only pinned revision & required inference files
    for fname in REQUIRED_FILES:
        if fname not in siblings:
            raise FileNotFoundError(
                f"Required file '{fname}' missing in {REPO_ID}@{PINNED_REVISION}"
            )
        expected_size = int(siblings[fname]["size"])
        lfs_info = siblings[fname].get("lfs")
        expected_lfs_sha = lfs_info.get("sha256") if isinstance(lfs_info, dict) else None

        downloaded_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=fname,
                revision=PINNED_REVISION,
            )
        )
        local_dir = downloaded_path.parent
        actual_size = downloaded_path.stat().st_size
        actual_sha = _sha256(downloaded_path)

        if actual_size != expected_size:
            raise RuntimeError(
                f"Size mismatch for {fname}: expected {expected_size}, got {actual_size}"
            )
        lfs_verified = False
        if expected_lfs_sha:
            if actual_sha != expected_lfs_sha:
                raise RuntimeError(
                    f"LFS SHA-256 mismatch for {fname}: expected {expected_lfs_sha}, got {actual_sha}"
                )
            lfs_verified = True

        file_inventory.append(
            {
                "filename": fname,
                "size_bytes": actual_size,
                "local_sha256": actual_sha,
                "upstream_lfs_sha256": expected_lfs_sha,
                "upstream_lfs_verified": lfs_verified,
            }
        )

    assert local_dir is not None

    # Gate F: CPU-only sequential smoke test on 3 manual pairs
    t_load0 = time.perf_counter()
    clf = DebertaNLIGroundingClassifier(model_name=str(local_dir), strict_fail_closed=True)
    clf._load()
    load_time_s = round(time.perf_counter() - t_load0, 3)

    smoke_pairs = [
        (
            "entailment",
            "DuckDB is an embedded analytical SQL database.",
            "DuckDB runs embedded SQL analytics.",
        ),
        ("contradiction", "The server port is 8000.", "The server port is 9999."),
        ("neutral", "Python 3.12 is installed.", "The user prefers dark mode in the CLI."),
    ]
    t_inf0 = time.perf_counter()
    smoke_results: list[dict[str, Any]] = []
    for expected_label, premise, hypothesis in smoke_pairs:
        res = clf.assess_grounding(premise, hypothesis)
        probs = {
            "entailment": res.entailment,
            "contradiction": res.contradiction,
            "neutral": res.neutral,
        }
        assert res.status == "OK"
        assert all(math.isfinite(v) for v in probs.values())
        top_label = max(probs, key=lambda k: probs[k])
        smoke_results.append(
            {
                "expected": expected_label,
                "predicted": top_label,
                "scores": {k: round(v, 4) for k, v in probs.items()},
                "matched": top_label == expected_label,
            }
        )
    inference_time_ms = round((time.perf_counter() - t_inf0) * 1000.0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    # Release model resources
    del clf
    gc.collect()

    manifest = {
        "repo_id": REPO_ID,
        "pinned_revision": PINNED_REVISION,
        "license": "apache-2.0",
        "acquisition_date_utc": datetime.now(UTC).isoformat(),
        "cache_location": str(local_dir),
        "file_inventory": file_inventory,
        "gate_f_smoke_test": {
            "load_time_seconds": load_time_s,
            "inference_time_ms_3_pairs": inference_time_ms,
            "peak_rss_mb": peak_rss_mb,
            "results": smoke_results,
        },
    }
    out_path = Path("data/calibration/nli_model_acquisition_manifest.json")
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
