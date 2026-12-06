"""
Artifact Integrity and Run Directory Management for RAGnarok (Mission B2).

Ensures isolated non-overwriting run directories, deterministic SHA-256
checksumming, explicit partial/failed run markers, and post-run verification.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ragnarok.experiments.determinism import canonical_json_dumps
from ragnarok.experiments.manifest import sha256_file


@dataclass(frozen=True)
class ArtifactRecord:
    """Metadata and integrity hash for a single written experiment artifact."""

    relative_path: str
    sha256: str
    size_bytes: int
    status: str = "COMPLETE"

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "status": self.status,
        }


def generate_run_id(prefix: str = "run") -> str:
    """Generate a collision-resistant UTC-timestamped run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{uuid4().hex[:12]}"


class ArtifactManager:
    """Manages isolated experiment output directories and SHA-256 artifact integrity."""

    def __init__(self, base_dir: Path | str = "data/experiments") -> None:
        self.base_dir = Path(base_dir)

    def allocate_run_dir(
        self,
        experiment_id: str,
        run_id: str | None = None,
    ) -> tuple[str, Path]:
        """Allocate a fresh, non-existing run directory; never silently overwrites."""
        if (
            not experiment_id
            or "/" in experiment_id
            or "\\" in experiment_id
            or ".." in experiment_id
        ):
            raise ValueError("experiment_id must be non-empty and free of path separators")
        resolved_run_id = run_id or generate_run_id()
        if "/" in resolved_run_id or "\\" in resolved_run_id or ".." in resolved_run_id:
            raise ValueError("run_id must not contain path separators")
        run_dir = self.base_dir / f"{experiment_id}__{resolved_run_id}"
        if run_dir.exists():
            raise FileExistsError(
                f"Run directory already exists and cannot be overwritten: {run_dir}"
            )
        run_dir.mkdir(parents=True, exist_ok=False)
        return resolved_run_id, run_dir

    @staticmethod
    def write_json_artifact(
        run_dir: Path,
        relative_path: str,
        payload: Any,
        *,
        indent: int | None = 2,
        status: str = "COMPLETE",
    ) -> ArtifactRecord:
        """Write canonical JSON to run_dir/relative_path and return its ArtifactRecord."""
        target = (run_dir / relative_path).resolve()
        if run_dir.resolve() not in target.parents:
            raise ValueError(f"Artifact path escapes run_dir: {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        content = canonical_json_dumps(payload, indent=indent) + "\n"
        target.write_text(content, encoding="utf-8")
        return ArtifactRecord(
            relative_path=Path(relative_path).as_posix(),
            sha256=sha256_file(target),
            size_bytes=target.stat().st_size,
            status=status,
        )

    @staticmethod
    def write_text_artifact(
        run_dir: Path,
        relative_path: str,
        content: str,
        *,
        status: str = "COMPLETE",
    ) -> ArtifactRecord:
        """Write UTF-8 text to run_dir/relative_path and return its ArtifactRecord."""
        target = (run_dir / relative_path).resolve()
        if run_dir.resolve() not in target.parents:
            raise ValueError(f"Artifact path escapes run_dir: {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return ArtifactRecord(
            relative_path=Path(relative_path).as_posix(),
            sha256=sha256_file(target),
            size_bytes=target.stat().st_size,
            status=status,
        )

    @staticmethod
    def checksum_directory(run_dir: Path) -> dict[str, str]:
        """Return sorted relative_path -> sha256 for all regular files in run_dir."""
        if not run_dir.exists():
            return {}
        checksums: dict[str, str] = {}
        for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
            rel = path.relative_to(run_dir).as_posix()
            checksums[rel] = sha256_file(path)
        return checksums

    @staticmethod
    def mark_partial(run_dir: Path, reason: str, *, error_type: str = "RuntimeError") -> Path:
        """Write an explicit PARTIAL_RUN.marker.json so incomplete outputs are identifiable."""
        run_dir.mkdir(parents=True, exist_ok=True)
        marker = run_dir / "PARTIAL_RUN.marker.json"
        payload = {
            "status": "PARTIAL_OR_FAILED",
            "marked_at_utc": datetime.now(UTC).isoformat(),
            "error_type": error_type,
            "reason": reason,
        }
        marker.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return marker

    @staticmethod
    def verify_artifacts(
        run_dir: Path, expected_checksums: dict[str, str]
    ) -> tuple[bool, list[str]]:
        """Verify all expected artifact paths exist and match their recorded SHA-256."""
        errors: list[str] = []
        for rel_path, expected_sha in sorted(expected_checksums.items()):
            target = run_dir / rel_path
            if not target.exists():
                errors.append(f"missing:{rel_path}")
                continue
            actual_sha = sha256_file(target)
            if actual_sha != expected_sha:
                errors.append(f"mismatch:{rel_path}")
        return len(errors) == 0, errors
