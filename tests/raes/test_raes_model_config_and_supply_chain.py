"""
Deterministic unit tests for P3.1 RAES model configuration, supply-chain pinning,
offline artifact resolution, and fail-closed SHA-256 manifest verification.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragnarok.core.config import (
    RaesArtifactResolutionPolicy,
    RaesModelActivationState,
    RaesModelBackend,
    RaesModelConfig,
    RaesModelRole,
    RaesModelSpecConfig,
    RaesSecurityMode,
    load_config,
)
from ragnarok.core.model_artifacts import (
    REQUIRED_MODEL_FILES,
    ArtifactResolutionError,
    ArtifactVerificationError,
    evaluate_model_readiness,
    generate_unified_manifest,
    load_manifest,
    resolve_cached_snapshot_dir,
    verify_model_against_manifest,
)

J10_REPO = "ProtectAI/deberta-v3-base-prompt-injection-v2"
J10_REV = "90c9989b1a342275dd0d1a95aad283c04e075671"
C09_REPO = "cross-encoder/nli-deberta-v3-base"
C09_REV = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"


def _create_fake_snapshot(hub_root: Path, repo_id: str, revision: str, label_prefix: str) -> Path:
    snap_dir = hub_root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    snap_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "added_tokens.json": "{}",
        "config.json": json.dumps(
            {
                "model_type": "deberta-v2",
                "architectures": ["DebertaV2ForSequenceClassification"],
                "id2label": {"0": f"{label_prefix}_0", "1": f"{label_prefix}_1"},
            }
        ),
        "model.safetensors": f"fake-safetensors-{repo_id}-{revision}",
        "special_tokens_map.json": "{}",
        "spm.model": f"fake-spm-{revision}",
        "tokenizer.json": f'{{"rev": "{revision}"}}',
        "tokenizer_config.json": json.dumps(
            {"tokenizer_class": "DebertaV2Tokenizer", "model_max_length": 512}
        ),
    }
    for name in REQUIRED_MODEL_FILES:
        (snap_dir / name).write_text(payloads[name], encoding="utf-8")
    return snap_dir


def test_valid_j10_and_c09_default_configuration() -> None:
    cfg = RaesModelConfig()
    assert cfg.j10.role == RaesModelRole.J10
    assert cfg.j10.repo_id == J10_REPO
    assert cfg.j10.revision == J10_REV
    assert cfg.j10.enabled is False
    assert cfg.j10.window_size_tokens == 512
    assert cfg.j10.window_stride_tokens == 64
    assert cfg.j10.max_windows_per_passage == 4

    assert cfg.c09.role == RaesModelRole.C09
    assert cfg.c09.repo_id == C09_REPO
    assert cfg.c09.revision == C09_REV
    assert cfg.c09.enabled is False

    assert cfg.local_files_only is True
    assert cfg.production_activation_gate_passed is False
    assert cfg.max_p95_latency_seconds == 2.5
    assert cfg.max_total_rss_gib == 6.0
    assert cfg.onnx_int8_max_recall_drop == 0.01


@pytest.mark.parametrize(
    "bad_rev", ["main", "master", "HEAD", "v1.0.0", "1234abcd", "A" * 40, "g" * 40]
)
def test_invalid_and_floating_revisions_rejected(bad_rev: str) -> None:
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(role=RaesModelRole.J10, repo_id=J10_REPO, revision=bad_rev)


@pytest.mark.parametrize(
    "bad_repo",
    ["deberta-v3-base", "https://huggingface.co/org/model", "../evil/model", "org/model name", ""],
)
def test_invalid_model_repo_ids_rejected(bad_repo: str) -> None:
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(role=RaesModelRole.J10, repo_id=bad_repo, revision=J10_REV)


def test_unsupported_backend_rejected() -> None:
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(
            role=RaesModelRole.C09,
            repo_id=C09_REPO,
            revision=C09_REV,
            backend="torchscript_pickle",  # type: ignore[arg-type]
        )


def test_invalid_local_only_and_strict_bool_rejected() -> None:
    with pytest.raises(ValidationError):
        RaesModelConfig(
            local_files_only=True,
            j10=RaesModelSpecConfig(
                role=RaesModelRole.J10,
                repo_id=J10_REPO,
                revision=J10_REV,
                local_files_only=False,
            ),
        )
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            enabled="true",  # type: ignore[arg-type]
        )


def test_invalid_thread_sequence_and_path_limits_rejected() -> None:
    with pytest.raises(ValidationError):
        RaesModelConfig(
            cpu_thread_limit=2,
            j10=RaesModelSpecConfig(
                role=RaesModelRole.J10,
                repo_id=J10_REPO,
                revision=J10_REV,
                inference_threads=4,
            ),
        )
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            max_sequence_length=1024,
        )
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            window_size_tokens=256,
            window_stride_tokens=256,
        )
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            artifact_resolution_policy=RaesArtifactResolutionPolicy.LOCAL_DIR,
            local_artifact_dir="../outside/cache",
        )


def test_safe_serialization_restriction_enforced(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            backend=RaesModelBackend.PYTORCH_SAFETENSORS,
            require_safetensors=False,
        )

    hub = tmp_path / "hub"
    snap = _create_fake_snapshot(hub, J10_REPO, J10_REV, "J10")
    _create_fake_snapshot(hub, C09_REPO, C09_REV, "C09")
    manifest_path = tmp_path / "manifest.json"
    cfg = RaesModelConfig(cache_dir=str(hub), manifest_path=str(manifest_path))
    manifest = generate_unified_manifest(cfg, output_path=manifest_path, cache_dir=str(hub))

    (snap / "pytorch_model.bin").write_bytes(b"pickle-payload")
    with pytest.raises(ArtifactVerificationError, match="Unsafe checkpoint file"):
        verify_model_against_manifest(cfg.j10, manifest, cache_dir=str(hub))


def test_activation_readiness_cannot_be_inferred_from_cache_or_enabled_without_gate(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match="production_activation_gate_passed"):
        RaesModelConfig(
            production_activation_gate_passed=False,
            allow_unvalidated_dev_activation=False,
            j10=RaesModelSpecConfig(
                role=RaesModelRole.J10,
                repo_id=J10_REPO,
                revision=J10_REV,
                enabled=True,
            ),
        )

    hub = tmp_path / "hub"
    _create_fake_snapshot(hub, J10_REPO, J10_REV, "J10")
    _create_fake_snapshot(hub, C09_REPO, C09_REV, "C09")
    manifest_path = tmp_path / "missing_manifest.json"
    cfg = RaesModelConfig(cache_dir=str(hub), manifest_path=str(manifest_path))

    # Cached on disk without manifest -> ARTIFACT_AVAILABLE, never VERIFIED or VALIDATED
    assert (
        evaluate_model_readiness(cfg.j10, cfg, manifest_path=manifest_path, cache_dir=str(hub))
        == RaesModelActivationState.ARTIFACT_AVAILABLE
    )

    generate_unified_manifest(cfg, output_path=manifest_path, cache_dir=str(hub))
    # Verified manifest without production gate -> ARTIFACT_VERIFIED, still not VALIDATED
    assert (
        evaluate_model_readiness(cfg.j10, cfg, manifest_path=manifest_path, cache_dir=str(hub))
        == RaesModelActivationState.ARTIFACT_VERIFIED
    )


def test_offline_verification_and_failure_modes(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    j10_snap = _create_fake_snapshot(hub, J10_REPO, J10_REV, "J10")
    c09_snap = _create_fake_snapshot(hub, C09_REPO, C09_REV, "C09")
    manifest_path = tmp_path / "model_artifact_manifest.json"

    cfg = RaesModelConfig(cache_dir=str(hub), manifest_path=str(manifest_path))
    generate_unified_manifest(cfg, output_path=manifest_path, cache_dir=str(hub))
    manifest, manifest_sha = load_manifest(manifest_path)

    # Independent J10 and C09 verification succeeds offline
    j10_res = verify_model_against_manifest(
        cfg.j10, manifest, manifest_sha256=manifest_sha, cache_dir=str(hub)
    )
    c09_res = verify_model_against_manifest(
        cfg.c09, manifest, manifest_sha256=manifest_sha, cache_dir=str(hub)
    )
    assert j10_res.verified is True and j10_res.repo_id == J10_REPO
    assert c09_res.verified is True and c09_res.repo_id == C09_REPO

    # Unexpected file fails strict inventory
    (j10_snap / "unexpected.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="Unexpected files"):
        verify_model_against_manifest(cfg.j10, manifest, cache_dir=str(hub))
    (j10_snap / "unexpected.txt").unlink()

    # Changed file fails checksum verification
    orig_tok = (c09_snap / "tokenizer.json").read_text(encoding="utf-8")
    (c09_snap / "tokenizer.json").write_text(orig_tok + " ", encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="Size mismatch"):
        verify_model_against_manifest(cfg.c09, manifest, cache_dir=str(hub))
    (c09_snap / "tokenizer.json").write_text("X" + orig_tok[1:], encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="SHA-256 checksum mismatch"):
        verify_model_against_manifest(cfg.c09, manifest, cache_dir=str(hub))
    (c09_snap / "tokenizer.json").write_text(orig_tok, encoding="utf-8")

    # Missing file fails verification
    (j10_snap / "spm.model").unlink()
    with pytest.raises(ArtifactVerificationError, match="Missing required file"):
        verify_model_against_manifest(cfg.j10, manifest, cache_dir=str(hub))

    # Wrong revision or wrong identity fails verification
    wrong_rev_spec = RaesModelSpecConfig(
        role=RaesModelRole.C09, repo_id=C09_REPO, revision="0" * 40
    )
    with pytest.raises(ArtifactVerificationError, match="Revision mismatch"):
        verify_model_against_manifest(wrong_rev_spec, manifest, cache_dir=str(hub))

    wrong_repo_spec = RaesModelSpecConfig(
        role=RaesModelRole.C09, repo_id="other/model", revision=C09_REV
    )
    with pytest.raises(ArtifactVerificationError, match="Repository mismatch"):
        verify_model_against_manifest(wrong_repo_spec, manifest, cache_dir=str(hub))


def test_no_automatic_download_when_snapshot_absent(tmp_path: Path) -> None:
    empty_hub = tmp_path / "empty_hub"
    empty_hub.mkdir()
    cfg = RaesModelConfig(cache_dir=str(empty_hub))
    with pytest.raises(ArtifactResolutionError, match="Offline snapshot directory missing"):
        resolve_cached_snapshot_dir(cfg.j10, cache_dir=str(empty_hub))


def test_existing_load_config_behavior_preserved() -> None:
    app_cfg = load_config()
    assert app_cfg.raes.enabled is False
    assert app_cfg.raes.security_mode == RaesSecurityMode.NORMAL
    assert app_cfg.raes.models.j10.enabled is False
    assert app_cfg.raes.models.c09.enabled is False
    assert app_cfg.raes.models.production_activation_gate_passed is False
    assert app_cfg.raes.models.local_files_only is True
