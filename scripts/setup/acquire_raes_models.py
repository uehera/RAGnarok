#!/usr/bin/env python3
"""
Unified RAES Local Model Acquisition & Offline SHA-256 Verification Workflow (P3.1).

Supports J10 (ProtectAI/deberta-v3-base-prompt-injection-v2) and
C09 (cross-encoder/nli-deberta-v3-base) using immutable commit SHAs,
safetensors-only enforcement, and fail-closed offline SHA-256 verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ragnarok.core.config import (
    RaesModelConfig,
    RaesModelSpecConfig,
    load_config,
    resolve_repo_path,
)
from ragnarok.core.model_artifacts import (
    REQUIRED_MODEL_FILES,
    ArtifactResolutionError,
    ArtifactVerificationError,
    default_hf_hub_cache_dir,
    generate_unified_manifest,
    load_manifest,
    resolve_cached_snapshot_dir,
    verify_model_against_manifest,
)


def _acquire_missing_files_if_needed(
    spec: RaesModelSpecConfig,
    cache_dir: str | None = None,
) -> tuple[Path, list[str]]:
    """
    Inspect local cache first. Download only missing required files from the exact
    pinned repo_id + revision without overwriting existing cached files.
    """
    try:
        snapshot_dir = resolve_cached_snapshot_dir(spec, cache_dir=cache_dir)
        present = {p.name for p in snapshot_dir.iterdir() if p.is_file()}
        missing = [f for f in REQUIRED_MODEL_FILES if f not in present]
        if not missing:
            return snapshot_dir, []
    except ArtifactResolutionError:
        missing = list(REQUIRED_MODEL_FILES)

    from huggingface_hub import hf_hub_download

    hub_cache = default_hf_hub_cache_dir(cache_dir)
    downloaded: list[str] = []
    resolved_dir: Path | None = None
    for filename in missing:
        local_file = Path(
            hf_hub_download(
                repo_id=spec.repo_id,
                filename=filename,
                revision=spec.revision,
                cache_dir=str(hub_cache),
                local_files_only=False,
            )
        )
        resolved_dir = local_file.parent
        downloaded.append(filename)

    assert resolved_dir is not None
    return resolved_dir, downloaded


def _selected_specs(model_cfg: RaesModelConfig, role: str) -> list[RaesModelSpecConfig]:
    if role == "j10":
        return [model_cfg.j10]
    if role == "c09":
        return [model_cfg.c09]
    return [model_cfg.j10, model_cfg.c09]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified RAES J10/C09 model acquisition and offline SHA-256 verification."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--verify-only",
        action="store_true",
        help="Strictly offline verification against the unified SHA-256 manifest.",
    )
    mode_group.add_argument(
        "--generate-manifest",
        action="store_true",
        help="Generate/reconcile unified SHA-256 manifest from verified local cache (no network).",
    )
    mode_group.add_argument(
        "--acquire",
        action="store_true",
        help="Acquire missing pinned files if absent locally, then generate & verify manifest.",
    )
    parser.add_argument(
        "--role",
        choices=["all", "j10", "c09"],
        default="all",
        help="Model role to process (default: all).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Override manifest path (default: config.raes.models.manifest_path).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Override Hugging Face hub cache directory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    app_cfg = load_config()
    model_cfg = app_cfg.raes.models
    manifest_path = (
        args.manifest if args.manifest is not None else resolve_repo_path(model_cfg.manifest_path)
    )
    cache_dir = args.cache_dir or model_cfg.cache_dir

    report: dict[str, Any] = {
        "mode": (
            "verify_only"
            if args.verify_only
            else "generate_manifest"
            if args.generate_manifest
            else "acquire"
        ),
        "manifest_path": str(manifest_path),
        "results": {},
    }

    try:
        if args.acquire:
            for spec in _selected_specs(model_cfg, args.role):
                _, downloaded = _acquire_missing_files_if_needed(spec, cache_dir=cache_dir)
                report["results"][spec.role.value] = {"downloaded_files": downloaded}

        if args.generate_manifest or args.acquire:
            generate_unified_manifest(model_cfg, output_path=manifest_path, cache_dir=cache_dir)

        manifest, manifest_sha = load_manifest(manifest_path)
        report["manifest_sha256"] = manifest_sha

        for spec in _selected_specs(model_cfg, args.role):
            res = verify_model_against_manifest(
                spec,
                manifest,
                manifest_sha256=manifest_sha,
                cache_dir=cache_dir,
            )
            entry = report["results"].setdefault(spec.role.value, {})
            entry.update(
                {
                    "role": res.role.value,
                    "repo_id": res.repo_id,
                    "revision": res.revision,
                    "verified": res.verified,
                    "file_count": res.file_count,
                    "total_bytes": res.total_bytes,
                }
            )
        report["status"] = "VERIFIED"
        exit_code = 0
    except (ArtifactResolutionError, ArtifactVerificationError, OSError, ValueError) as exc:
        report["status"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"
        exit_code = 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"RAES Model Artifact Status: {report['status']}")
        if "manifest_sha256" in report:
            print(f"Manifest SHA-256: {report['manifest_sha256']}")
        for role_key, info in report["results"].items():
            print(
                f"  - [{role_key}] {info.get('repo_id')}@{info.get('revision')} "
                f"verified={info.get('verified')} files={info.get('file_count')} "
                f"bytes={info.get('total_bytes')}"
            )
        if exit_code != 0:
            print(f"Error: {report.get('error')}", file=sys.stderr)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
