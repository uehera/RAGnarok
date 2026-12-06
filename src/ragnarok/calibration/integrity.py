"""
AUD-01 Calibration Profile Hash Governance & Sidecar Integrity Utilities.

Distinguishes:
1. Canonical payload hash (`profile_sha256` inside JSON, computed excluding `profile_sha256`).
2. Full-file SHA-256 stored in an external `<profile>.json.sha256` sidecar file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class ProfileIntegrityResult(BaseModel):
    profile_path: str
    sidecar_path: str
    canonical_payload_sha256: str
    embedded_profile_sha256: str | None
    canonical_payload_match: bool
    full_file_sha256: str
    sidecar_sha256: str | None
    sidecar_match: bool
    valid: bool


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_profile_payload_sha256(profile_data: dict[str, Any]) -> str:
    """Computes SHA-256 over the canonical JSON payload excluding `profile_sha256`."""
    without_key = {k: v for k, v in profile_data.items() if k != "profile_sha256"}
    return hashlib.sha256(json.dumps(without_key, indent=2).encode("utf-8")).hexdigest()


def write_profile_sha256_sidecar(profile_path: Path, overwrite: bool = False) -> Path:
    """Writes `<profile_path>.sha256` for the complete serialized file without modifying the profile."""
    sidecar_path = Path(f"{profile_path}.sha256")
    if sidecar_path.exists() and not overwrite:
        raise FileExistsError(f"Sidecar already exists: {sidecar_path}")
    file_sha = compute_file_sha256(profile_path)
    sidecar_path.write_text(f"{file_sha}  {profile_path.name}\n", encoding="utf-8")
    return sidecar_path


def verify_calibration_profile_integrity(
    profile_path: Path,
    sidecar_path: Path | None = None,
) -> ProfileIntegrityResult:
    """Verifies both canonical payload hash (`profile_sha256`) and full-file `.sha256` sidecar."""
    sc_path = sidecar_path or Path(f"{profile_path}.sha256")
    raw_bytes = profile_path.read_bytes()
    full_sha = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))

    canonical_sha = compute_canonical_profile_payload_sha256(data)
    embedded_sha = data.get("profile_sha256")
    canonical_ok = embedded_sha == canonical_sha if embedded_sha is not None else True

    sidecar_sha: str | None = None
    sidecar_ok = False
    if sc_path.exists():
        first_line = sc_path.read_text(encoding="utf-8").strip().splitlines()[0]
        sidecar_sha = first_line.split()[0].strip()
        sidecar_ok = sidecar_sha == full_sha

    return ProfileIntegrityResult(
        profile_path=str(profile_path),
        sidecar_path=str(sc_path),
        canonical_payload_sha256=canonical_sha,
        embedded_profile_sha256=embedded_sha,
        canonical_payload_match=canonical_ok,
        full_file_sha256=full_sha,
        sidecar_sha256=sidecar_sha,
        sidecar_match=sidecar_ok,
        valid=(canonical_ok and sidecar_ok),
    )
