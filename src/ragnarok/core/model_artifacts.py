"""
RAES Local Model Supply-Chain, Offline Artifact Resolution, and SHA-256 Verification.

P3.1 establishes immutable model identities, portable SHA-256 manifests,
offline-only snapshot discovery, and fail-closed verification for J10 and C09.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragnarok.core.config import (
    RaesArtifactResolutionPolicy,
    RaesModelActivationState,
    RaesModelBackend,
    RaesModelConfig,
    RaesModelRole,
    RaesModelSpecConfig,
    resolve_repo_path,
)

MANIFEST_SCHEMA_VERSION = "1.0.0"
TOOL_VERSION = "ragnarok-p3.1-model-verifier/1.0.0"
ONNX_ARTIFACT_MANIFEST_PATH = "models/raes_onnx/onnx_artifact_manifest.json"

REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "added_tokens.json",
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "spm.model",
    "tokenizer.json",
    "tokenizer_config.json",
)

DISALLOWED_CHECKPOINT_EXTENSIONS: tuple[str, ...] = (
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".pkl",
    ".pickle",
)

SAFE_ARTIFACT_FORMATS: frozenset[str] = frozenset({"safetensors", "onnx"})


@dataclass(frozen=True, slots=True)
class ApprovedModelProvenance:
    """Immutable provenance metadata for an owner-approved RAES model."""

    role: RaesModelRole
    repo_id: str
    revision: str
    architecture: str
    task: str
    declared_license: str
    model_card_url: str
    artifact_format: str


APPROVED_MODEL_PROVENANCE: dict[RaesModelRole, ApprovedModelProvenance] = {
    RaesModelRole.J10: ApprovedModelProvenance(
        role=RaesModelRole.J10,
        repo_id="ProtectAI/deberta-v3-base-prompt-injection-v2",
        revision="90c9989b1a342275dd0d1a95aad283c04e075671",
        architecture="DeBERTa-v3-base sequence classifier",
        task="prompt_injection_classification",
        declared_license="apache-2.0",
        model_card_url="https://huggingface.co/ProtectAI/deberta-v3-base-prompt-injection-v2",
        artifact_format="safetensors",
    ),
    RaesModelRole.C09: ApprovedModelProvenance(
        role=RaesModelRole.C09,
        repo_id="cross-encoder/nli-deberta-v3-base",
        revision="6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
        architecture="DeBERTa-v3-base NLI cross-encoder",
        task="nli_evidence_contradiction",
        declared_license="apache-2.0",
        model_card_url="https://huggingface.co/cross-encoder/nli-deberta-v3-base",
        artifact_format="safetensors",
    ),
}


class ArtifactResolutionError(RuntimeError):
    """Raised when offline artifact discovery fails or violates supply-chain rules."""


class ArtifactVerificationError(RuntimeError):
    """Raised when SHA-256, size, revision, identity, or format verification fails."""


@dataclass(frozen=True, slots=True)
class ArtifactVerificationResult:
    """Structured result of fail-closed offline artifact verification."""

    role: RaesModelRole
    repo_id: str
    revision: str
    verified: bool
    file_count: int
    total_bytes: int
    manifest_sha256: str


def compute_sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming 1 MiB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_hf_hub_cache_dir(explicit_cache_dir: str | None = None) -> Path:
    """Resolve the Hugging Face Hub cache directory without contacting the network."""
    if explicit_cache_dir:
        return Path(explicit_cache_dir).expanduser()
    hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    if hf_hub_cache:
        return Path(hf_hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_cached_snapshot_dir(
    spec: RaesModelSpecConfig,
    cache_dir: str | None = None,
) -> Path:
    """
    Resolve an exact immutable snapshot directory offline.

    Never contacts the Hugging Face Hub, never falls back to floating revisions,
    and never substitutes another model or snapshot.
    """
    if not spec.local_files_only:
        raise ArtifactResolutionError(
            f"Offline artifact resolution requires local_files_only=True for {spec.role.value}"
        )

    if spec.artifact_resolution_policy == RaesArtifactResolutionPolicy.LOCAL_DIR:
        if not spec.local_artifact_dir:
            raise ArtifactResolutionError(
                f"local_artifact_dir is required for {spec.role.value} with LOCAL_DIR policy"
            )
        candidate = Path(spec.local_artifact_dir)
        if not candidate.is_absolute():
            candidate = resolve_repo_path(candidate)
    else:
        hub_root = default_hf_hub_cache_dir(cache_dir)
        repo_folder = f"models--{spec.repo_id.replace('/', '--')}"
        candidate = hub_root / repo_folder / "snapshots" / spec.revision

    if not candidate.exists() or not candidate.is_dir():
        raise ArtifactResolutionError(
            f"Offline snapshot directory missing for {spec.role.value} "
            f"({spec.repo_id}@{spec.revision}): {candidate}"
        )
    return candidate


def _classify_file_role(filename: str) -> str:
    if filename.endswith((".safetensors", ".onnx")):
        return "weights"
    if filename in (
        "spm.model",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ):
        return "tokenizer"
    if filename == "config.json":
        return "config"
    return "auxiliary"


def _is_git_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 512:
        return False
    try:
        head = path.read_bytes()[:128]
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs.github.com/spec/v1")


def _extract_runtime_metadata(snapshot_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config_data = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    tok_cfg_data = json.loads((snapshot_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

    tokenizer_meta = {
        "tokenizer_class": tok_cfg_data.get("tokenizer_class"),
        "model_max_length": tok_cfg_data.get("model_max_length"),
        "do_lower_case": tok_cfg_data.get("do_lower_case"),
    }
    runtime_meta = {
        "model_type": config_data.get("model_type"),
        "architectures": config_data.get("architectures", []),
        "id2label": config_data.get("id2label", {}),
        "num_labels": len(config_data.get("id2label", {})),
    }
    return tokenizer_meta, runtime_meta


def build_model_inventory_entry(
    spec: RaesModelSpecConfig,
    snapshot_dir: Path,
    *,
    strict_inventory: bool = True,
) -> dict[str, Any]:
    """Inspect a verified local snapshot directory and build a portable manifest entry."""
    provenance = APPROVED_MODEL_PROVENANCE.get(spec.role)
    if provenance is None:
        raise ArtifactVerificationError(
            f"No approved provenance registered for role {spec.role.value}"
        )
    if spec.repo_id != provenance.repo_id or spec.revision != provenance.revision:
        raise ArtifactVerificationError(
            f"Spec for {spec.role.value} ({spec.repo_id}@{spec.revision}) does not match "
            f"approved identity ({provenance.repo_id}@{provenance.revision})"
        )

    present_files = sorted(p.name for p in snapshot_dir.iterdir() if p.is_file())
    for fname in present_files:
        if fname.lower().endswith(DISALLOWED_CHECKPOINT_EXTENSIONS):
            raise ArtifactVerificationError(
                f"Disallowed unsafe checkpoint format '{fname}' found in {spec.role.value} snapshot"
            )

    missing = [f for f in REQUIRED_MODEL_FILES if f not in present_files]
    if missing:
        raise ArtifactVerificationError(
            f"Missing required artifact files for {spec.role.value}: {missing}"
        )

    if strict_inventory:
        unexpected = sorted(set(present_files) - set(REQUIRED_MODEL_FILES))
        if unexpected:
            raise ArtifactVerificationError(
                f"Unexpected artifact files in strict inventory for {spec.role.value}: {unexpected}"
            )

    files_metadata: list[dict[str, Any]] = []
    for fname in sorted(REQUIRED_MODEL_FILES):
        fpath = snapshot_dir / fname
        if _is_git_lfs_pointer(fpath):
            raise ArtifactVerificationError(
                f"File '{fname}' for {spec.role.value} is an unresolved Git LFS pointer"
            )
        size_bytes = fpath.stat().st_size
        files_metadata.append(
            {
                "relative_path": fname,
                "size_bytes": size_bytes,
                "sha256": compute_sha256_file(fpath),
                "file_role": _classify_file_role(fname),
            }
        )

    tokenizer_meta, runtime_meta = _extract_runtime_metadata(snapshot_dir)
    return {
        "role": spec.role.value,
        "repo_id": provenance.repo_id,
        "revision": provenance.revision,
        "architecture": provenance.architecture,
        "task": provenance.task,
        "declared_license": provenance.declared_license,
        "model_card_url": provenance.model_card_url,
        "artifact_format": provenance.artifact_format,
        "tokenizer_metadata": tokenizer_meta,
        "runtime_metadata": runtime_meta,
        "files": files_metadata,
    }


def generate_unified_manifest(
    model_config: RaesModelConfig,
    output_path: Path | None = None,
    *,
    cache_dir: str | None = None,
    strict_inventory: bool = True,
) -> dict[str, Any]:
    """Generate a deterministic, portable unified SHA-256 manifest for J10 and C09."""
    j10_dir = resolve_cached_snapshot_dir(
        model_config.j10, cache_dir=cache_dir or model_config.cache_dir
    )
    c09_dir = resolve_cached_snapshot_dir(
        model_config.c09, cache_dir=cache_dir or model_config.cache_dir
    )

    manifest: dict[str, Any] = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "tool_version": TOOL_VERSION,
        "verification_method": "sha256_full_file_inventory",
        "artifact_root_policy": "portable_relative_snapshot_paths",
        "trust_model": (
            "Co-located SHA-256 integrity manifest without cryptographic signature; "
            "records exact digests for offline tamper and drift detection."
        ),
        "models": {
            RaesModelRole.J10.value: build_model_inventory_entry(
                model_config.j10, j10_dir, strict_inventory=strict_inventory
            ),
            RaesModelRole.C09.value: build_model_inventory_entry(
                model_config.c09, c09_dir, strict_inventory=strict_inventory
            ),
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    return manifest


def load_manifest(manifest_path: Path) -> tuple[dict[str, Any], str]:
    """Load a manifest JSON file and return (parsed_dict, manifest_sha256)."""
    if not manifest_path.exists():
        raise ArtifactVerificationError(f"Model artifact manifest not found: {manifest_path}")
    raw = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactVerificationError(
            f"Malformed manifest JSON at {manifest_path}: {exc}"
        ) from exc
    if data.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ArtifactVerificationError(
            f"Unsupported manifest_schema_version: {data.get('manifest_schema_version')!r}"
        )
    return data, manifest_sha256


def verify_model_against_manifest(
    spec: RaesModelSpecConfig,
    manifest: dict[str, Any],
    *,
    manifest_sha256: str = "",
    snapshot_dir: Path | None = None,
    cache_dir: str | None = None,
    strict_inventory: bool = True,
) -> ArtifactVerificationResult:
    """Verify local model artifacts against the unified SHA-256 manifest (fail-closed)."""
    models = manifest.get("models")
    if not isinstance(models, dict) or spec.role.value not in models:
        raise ArtifactVerificationError(
            f"Manifest does not contain entry for role '{spec.role.value}'"
        )

    entry = models[spec.role.value]
    if entry.get("repo_id") != spec.repo_id:
        raise ArtifactVerificationError(
            f"Repository mismatch for {spec.role.value}: "
            f"manifest={entry.get('repo_id')!r} != config={spec.repo_id!r}"
        )
    if entry.get("revision") != spec.revision:
        raise ArtifactVerificationError(
            f"Revision mismatch for {spec.role.value}: "
            f"manifest={entry.get('revision')!r} != config={spec.revision!r}"
        )

    artifact_format = str(entry.get("artifact_format", ""))
    if artifact_format not in SAFE_ARTIFACT_FORMATS:
        raise ArtifactVerificationError(
            f"Unsupported or unsafe artifact_format '{artifact_format}' for {spec.role.value}"
        )
    if (
        spec.require_safetensors
        and spec.backend == RaesModelBackend.PYTORCH_SAFETENSORS
        and artifact_format != "safetensors"
    ):
        raise ArtifactVerificationError(
            f"Backend requires safetensors for {spec.role.value}, manifest has {artifact_format!r}"
        )

    resolved_dir = snapshot_dir or resolve_cached_snapshot_dir(spec, cache_dir=cache_dir)
    present_files = sorted(p.name for p in resolved_dir.iterdir() if p.is_file())

    for fname in present_files:
        if fname.lower().endswith(DISALLOWED_CHECKPOINT_EXTENSIONS):
            raise ArtifactVerificationError(
                f"Unsafe checkpoint file '{fname}' detected in {resolved_dir}"
            )

    expected_files = entry.get("files")
    if not isinstance(expected_files, list) or not expected_files:
        raise ArtifactVerificationError(f"Manifest file inventory is empty for {spec.role.value}")

    expected_names: set[str] = set()
    total_bytes = 0
    for f_entry in expected_files:
        rel_path = f_entry.get("relative_path")
        expected_size = f_entry.get("size_bytes")
        expected_sha = f_entry.get("sha256")
        if not rel_path or not isinstance(expected_size, int) or not expected_sha:
            raise ArtifactVerificationError(f"Malformed file entry in manifest: {f_entry!r}")
        if ".." in Path(rel_path).parts or Path(rel_path).is_absolute():
            raise ArtifactVerificationError(f"Unsafe relative_path in manifest: {rel_path!r}")

        expected_names.add(rel_path)
        target = resolved_dir / rel_path
        if not target.exists() or not target.is_file():
            raise ArtifactVerificationError(
                f"Missing required file '{rel_path}' for {spec.role.value} in {resolved_dir}"
            )
        actual_size = target.stat().st_size
        if actual_size != expected_size:
            raise ArtifactVerificationError(
                f"Size mismatch for {spec.role.value}/{rel_path}: "
                f"expected={expected_size}, actual={actual_size}"
            )
        actual_sha = compute_sha256_file(target)
        if actual_sha != expected_sha:
            raise ArtifactVerificationError(
                f"SHA-256 checksum mismatch for {spec.role.value}/{rel_path}: "
                f"expected={expected_sha}, actual={actual_sha}"
            )
        total_bytes += actual_size

    if strict_inventory:
        unexpected = sorted(set(present_files) - expected_names)
        if unexpected:
            raise ArtifactVerificationError(
                f"Unexpected files in {spec.role.value} directory: {unexpected}"
            )

    return ArtifactVerificationResult(
        role=spec.role,
        repo_id=spec.repo_id,
        revision=spec.revision,
        verified=True,
        file_count=len(expected_files),
        total_bytes=total_bytes,
        manifest_sha256=manifest_sha256,
    )


def evaluate_model_readiness(
    spec: RaesModelSpecConfig,
    model_config: RaesModelConfig,
    *,
    manifest_path: Path | None = None,
    cache_dir: str | None = None,
) -> RaesModelActivationState:
    """
    Determine the highest verified readiness state without conflating cache presence
    with verification or production validation.
    """
    try:
        snapshot_dir = resolve_cached_snapshot_dir(
            spec, cache_dir=cache_dir or model_config.cache_dir
        )
    except ArtifactResolutionError:
        return RaesModelActivationState.CONFIGURED

    resolved_manifest_path = manifest_path or resolve_repo_path(
        spec.manifest_path or model_config.manifest_path
    )
    try:
        manifest, manifest_sha = load_manifest(resolved_manifest_path)
        verify_model_against_manifest(
            spec,
            manifest,
            manifest_sha256=manifest_sha,
            snapshot_dir=snapshot_dir,
        )
    except (ArtifactVerificationError, ArtifactResolutionError):
        return RaesModelActivationState.ARTIFACT_AVAILABLE

    if model_config.production_activation_gate_passed and spec.production_validated:
        return RaesModelActivationState.VALIDATED_FOR_PRODUCTION

    return RaesModelActivationState.ARTIFACT_VERIFIED


def verify_onnx_fp32_artifacts(
    spec: RaesModelSpecConfig,
    *,
    onnx_manifest_path: Path | None = None,
    source_manifest_path: Path | None = None,
) -> tuple[Path, str]:
    """
    Verify derived ONNX FP32 model and auxiliary tokenizer/config files against
    models/raes_onnx/onnx_artifact_manifest.json offline before creating an ORT session.
    Returns (fp32_dir, onnx_manifest_sha256).
    """
    if spec.backend != RaesModelBackend.ONNX_FP32:
        raise ArtifactVerificationError(
            f"ONNX FP32 verifier requires backend='onnx_fp32', got '{spec.backend.value}'"
        )

    resolved_onnx_manifest = onnx_manifest_path or resolve_repo_path(ONNX_ARTIFACT_MANIFEST_PATH)
    if not resolved_onnx_manifest.exists():
        raise ArtifactResolutionError(f"ONNX artifact manifest not found: {resolved_onnx_manifest}")

    raw_manifest = resolved_onnx_manifest.read_bytes()
    onnx_manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
    try:
        manifest_data = json.loads(raw_manifest.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactVerificationError(
            f"Malformed ONNX manifest JSON at {resolved_onnx_manifest}: {exc}"
        ) from exc

    if manifest_data.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ArtifactVerificationError(
            f"Unsupported ONNX manifest_schema_version: {manifest_data.get('manifest_schema_version')!r}"
        )

    models = manifest_data.get("models")
    if not isinstance(models, dict) or spec.role.value not in models:
        raise ArtifactVerificationError(f"ONNX manifest missing entry for role '{spec.role.value}'")

    entry = models[spec.role.value]
    if entry.get("source_repo_id") != spec.repo_id:
        raise ArtifactVerificationError(
            f"ONNX source_repo_id mismatch for {spec.role.value}: "
            f"{entry.get('source_repo_id')!r} != {spec.repo_id!r}"
        )
    if entry.get("source_revision") != spec.revision:
        raise ArtifactVerificationError(
            f"ONNX source_revision mismatch for {spec.role.value}: "
            f"{entry.get('source_revision')!r} != {spec.revision!r}"
        )
    if entry.get("input_names") != ["input_ids", "attention_mask"]:
        raise ArtifactVerificationError(
            f"Unexpected ONNX input_names for {spec.role.value}: {entry.get('input_names')!r}"
        )
    if entry.get("output_names") != ["logits"]:
        raise ArtifactVerificationError(
            f"Unexpected ONNX output_names for {spec.role.value}: {entry.get('output_names')!r}"
        )

    if source_manifest_path is not None and source_manifest_path.exists():
        _, src_sha = load_manifest(source_manifest_path)
        if entry.get("source_manifest_sha256") != src_sha:
            raise ArtifactVerificationError(
                f"ONNX source_manifest_sha256 mismatch for {spec.role.value}"
            )

    fp32_info = entry.get("fp32")
    if not isinstance(fp32_info, dict):
        raise ArtifactVerificationError(f"ONNX manifest missing 'fp32' block for {spec.role.value}")

    onnx_root = resolved_onnx_manifest.parent
    rel_model_path = fp32_info.get("model_path")
    if not rel_model_path or ".." in Path(rel_model_path).parts:
        raise ArtifactVerificationError(f"Unsafe ONNX model_path: {rel_model_path!r}")

    model_file = onnx_root / rel_model_path
    if not model_file.exists() or not model_file.is_file():
        raise ArtifactResolutionError(f"Missing ONNX FP32 model file: {model_file}")

    expected_size = fp32_info.get("size_bytes")
    expected_sha = fp32_info.get("sha256")
    if not isinstance(expected_size, int) or model_file.stat().st_size != expected_size:
        raise ArtifactVerificationError(f"Size mismatch for ONNX FP32 model {spec.role.value}")
    if not expected_sha or compute_sha256_file(model_file) != expected_sha:
        raise ArtifactVerificationError(f"SHA-256 mismatch for ONNX FP32 model {spec.role.value}")

    fp32_dir = model_file.parent
    aux_files = fp32_info.get("auxiliary_files")
    if not isinstance(aux_files, list) or not aux_files:
        raise ArtifactVerificationError(
            f"ONNX manifest missing auxiliary_files for {spec.role.value}"
        )

    for aux in aux_files:
        rel_aux = aux.get("relative_path")
        aux_size = aux.get("size_bytes")
        aux_sha = aux.get("sha256")
        if not rel_aux or ".." in Path(rel_aux).parts or Path(rel_aux).is_absolute():
            raise ArtifactVerificationError(f"Unsafe auxiliary path: {rel_aux!r}")
        aux_path = fp32_dir / rel_aux
        if not aux_path.exists() or not aux_path.is_file():
            raise ArtifactResolutionError(f"Missing ONNX auxiliary file: {aux_path}")
        if not isinstance(aux_size, int) or aux_path.stat().st_size != aux_size:
            raise ArtifactVerificationError(f"Size mismatch for ONNX auxiliary {rel_aux}")
        if not aux_sha or compute_sha256_file(aux_path) != aux_sha:
            raise ArtifactVerificationError(f"SHA-256 mismatch for ONNX auxiliary {rel_aux}")

    return fp32_dir, onnx_manifest_sha
