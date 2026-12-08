"""
Process-Wide Thread-Safe RAES Neural Model Registry (P3.2).

Owns lazy singleton initialization, P3.1 SHA-256 artifact verification before
loading, independent J10/C09 lifecycle state, and CPU thread-limit ownership.
Does NOT wire models into RaesPipeline or mark models production-validated.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ragnarok.core.config import (
    RaesModelActivationState,
    RaesModelBackend,
    RaesModelConfig,
    RaesModelRole,
    RaesModelSpecConfig,
    resolve_repo_path,
)
from ragnarok.core.exceptions import (
    ModelAdapterError,
    ModelLoadError,
    ModelUnsupportedBackendError,
    RaesUnavailableError,
)
from ragnarok.core.model_artifacts import (
    ONNX_ARTIFACT_MANIFEST_PATH,
    ArtifactResolutionError,
    ArtifactVerificationError,
    load_manifest,
    resolve_cached_snapshot_dir,
    verify_model_against_manifest,
    verify_onnx_fp32_artifacts,
)
from ragnarok.guardrails.deberta_classifiers import (
    DebertaNLIGroundingClassifier,
    DebertaPromptInjectionClassifier,
)

RegistryStatusDetail = Literal[
    "disabled_by_config",
    "not_configured",
    "artifact_missing",
    "artifact_verification_failed",
    "loading",
    "runtime_ready",
    "inference_failed",
    "production_validation_pending",
    "validated_for_production",
]


@dataclass(frozen=True, slots=True)
class ModelRegistryStatus:
    """Point-in-time readiness and failure snapshot for a single RAES model role."""

    role: RaesModelRole
    readiness_state: RaesModelActivationState
    status_detail: RegistryStatusDetail
    loaded: bool
    production_validated: bool
    manifest_sha256: str | None = None
    last_error: str | None = None


@dataclass
class _ModelSlot:
    lock: threading.RLock
    fingerprint: tuple[Any, ...] | None = None
    adapter: Any = None
    readiness_state: RaesModelActivationState = RaesModelActivationState.CONFIGURED
    status_detail: RegistryStatusDetail = "not_configured"
    manifest_sha256: str | None = None
    last_error: str | None = None
    last_exception: BaseException | None = None


def _spec_fingerprint(spec: RaesModelSpecConfig, model_config: RaesModelConfig) -> tuple[Any, ...]:
    return (
        spec.role.value,
        spec.repo_id,
        spec.revision,
        spec.backend.value,
        spec.artifact_resolution_policy.value,
        spec.local_artifact_dir,
        spec.local_files_only,
        spec.require_safetensors,
        spec.max_sequence_length,
        spec.inference_threads,
        spec.inter_op_threads,
        spec.window_size_tokens,
        spec.window_stride_tokens,
        spec.max_windows_per_passage,
        model_config.cache_dir,
        model_config.manifest_path,
        model_config.require_artifact_verification,
    )


class RaesModelRegistry:
    """
    Thread-safe process-wide registry for J10 and C09 neural adapters.

    - Enforces per-role locking so J10 and C09 initialize independently.
    - Releases locks before callers invoke inference.
    - Never exposes partially initialized adapters.
    - Never promotes RUNTIME_SUPPORTED to VALIDATED_FOR_PRODUCTION.
    """

    def __init__(
        self,
        *,
        j10_factory: Callable[[RaesModelSpecConfig, RaesModelConfig], Any] | None = None,
        c09_factory: Callable[[RaesModelSpecConfig, RaesModelConfig], Any] | None = None,
        onnx_manifest_path: Path | None = None,
    ) -> None:
        self._slots: dict[RaesModelRole, _ModelSlot] = {
            RaesModelRole.J10: _ModelSlot(lock=threading.RLock()),
            RaesModelRole.C09: _ModelSlot(lock=threading.RLock()),
        }
        self._thread_lock = threading.Lock()
        self._applied_thread_limit: int | None = None
        self._j10_factory = j10_factory
        self._c09_factory = c09_factory
        self._onnx_manifest_path = onnx_manifest_path

    def _apply_cpu_thread_limit_once(self, cpu_thread_limit: int) -> None:
        with self._thread_lock:
            if self._applied_thread_limit is not None:
                return
            try:
                import torch

                torch.set_num_threads(cpu_thread_limit)
            except Exception:
                # Non-fatal if torch is unavailable in minimal test environments
                pass
            self._applied_thread_limit = cpu_thread_limit

    def _default_adapter(
        self, role: RaesModelRole, spec: RaesModelSpecConfig, model_config: RaesModelConfig
    ) -> Any:
        if role == RaesModelRole.J10:
            return DebertaPromptInjectionClassifier(
                spec=spec,
                model_config=model_config,
                local_files_only=spec.local_files_only,
                require_manifest=model_config.require_artifact_verification,
                onnx_manifest_path=self._onnx_manifest_path,
            )
        return DebertaNLIGroundingClassifier(
            spec=spec,
            model_config=model_config,
            strict_fail_closed=True,
            local_files_only=spec.local_files_only,
            require_manifest=model_config.require_artifact_verification,
            onnx_manifest_path=self._onnx_manifest_path,
        )

    def _verify_artifacts(
        self,
        slot: _ModelSlot,
        spec: RaesModelSpecConfig,
        model_config: RaesModelConfig,
    ) -> None:
        if spec.backend == RaesModelBackend.ONNX_INT8:
            raise ModelUnsupportedBackendError(
                "ONNX INT8 backend is rejected for J10/C09 due to P3.3 accuracy collapse"
            )
        if spec.backend not in (RaesModelBackend.PYTORCH_SAFETENSORS, RaesModelBackend.ONNX_FP32):
            raise ModelUnsupportedBackendError(
                f"Backend '{spec.backend.value}' is not supported by RAES adapters"
            )

        manifest_rel = spec.manifest_path or model_config.manifest_path
        src_manifest_path = Path(manifest_rel)
        if not src_manifest_path.is_absolute():
            src_manifest_path = resolve_repo_path(src_manifest_path)

        if spec.backend == RaesModelBackend.ONNX_FP32:
            resolved_onnx = self._onnx_manifest_path or resolve_repo_path(
                ONNX_ARTIFACT_MANIFEST_PATH
            )
            try:
                _, onnx_sha = verify_onnx_fp32_artifacts(
                    spec,
                    onnx_manifest_path=resolved_onnx,
                    source_manifest_path=(
                        src_manifest_path if model_config.require_artifact_verification else None
                    ),
                )
                slot.manifest_sha256 = onnx_sha
                slot.readiness_state = RaesModelActivationState.ARTIFACT_VERIFIED
                return
            except ArtifactResolutionError as exc:
                slot.readiness_state = RaesModelActivationState.CONFIGURED
                slot.status_detail = "artifact_missing"
                slot.last_error = "Configured ONNX model artifact is missing locally"
                slot.last_exception = exc
                raise RaesUnavailableError(
                    f"ONNX model artifact missing for {spec.role.value}",
                    context={"role": spec.role.value},
                ) from exc
            except ArtifactVerificationError as exc:
                slot.status_detail = "artifact_verification_failed"
                slot.last_error = "ONNX model artifact failed SHA-256 verification"
                slot.last_exception = exc
                raise ModelLoadError(
                    f"ONNX model artifact verification failed for {spec.role.value}",
                    context={"role": spec.role.value},
                ) from exc

        try:
            snapshot_dir = resolve_cached_snapshot_dir(spec, cache_dir=model_config.cache_dir)
            slot.readiness_state = RaesModelActivationState.ARTIFACT_AVAILABLE
        except ArtifactResolutionError as exc:
            slot.readiness_state = RaesModelActivationState.CONFIGURED
            slot.status_detail = "artifact_missing"
            slot.last_error = "Configured model artifact is missing locally"
            slot.last_exception = exc
            raise RaesUnavailableError(
                f"Model artifact missing for {spec.role.value}",
                context={"role": spec.role.value},
            ) from exc

        if model_config.require_artifact_verification:
            try:
                manifest, manifest_sha = load_manifest(src_manifest_path)
                verify_model_against_manifest(
                    spec,
                    manifest,
                    manifest_sha256=manifest_sha,
                    snapshot_dir=snapshot_dir,
                    cache_dir=model_config.cache_dir,
                )
                slot.manifest_sha256 = manifest_sha
                slot.readiness_state = RaesModelActivationState.ARTIFACT_VERIFIED
            except (ArtifactVerificationError, ArtifactResolutionError) as exc:
                slot.status_detail = "artifact_verification_failed"
                slot.last_error = "Model artifact failed SHA-256 verification"
                slot.last_exception = exc
                raise ModelLoadError(
                    f"Model artifact verification failed for {spec.role.value}",
                    context={"role": spec.role.value},
                ) from exc

    def get_adapter(self, role: RaesModelRole, model_config: RaesModelConfig) -> Any:
        """
        Return the lazily initialized singleton adapter for `role`, verifying
        configuration, offline availability, and SHA-256 manifest before loading.
        """
        spec = model_config.j10 if role == RaesModelRole.J10 else model_config.c09
        slot = self._slots[role]
        fingerprint = _spec_fingerprint(spec, model_config)

        with slot.lock:
            if model_config.dev_disable_models or not spec.enabled:
                slot.adapter = None
                slot.fingerprint = fingerprint
                slot.readiness_state = RaesModelActivationState.CONFIGURED
                slot.status_detail = "disabled_by_config"
                slot.last_error = None
                slot.last_exception = None
                raise RaesUnavailableError(
                    f"Model '{role.value}' is disabled by configuration",
                    context={"role": role.value},
                )

            if slot.adapter is not None and slot.fingerprint == fingerprint:
                return slot.adapter

            if slot.last_exception is not None and slot.fingerprint == fingerprint:
                raise slot.last_exception

            slot.fingerprint = fingerprint
            slot.status_detail = "loading"
            slot.last_error = None
            slot.last_exception = None

            self._apply_cpu_thread_limit_once(model_config.cpu_thread_limit)
            self._verify_artifacts(slot, spec, model_config)

            factory = self._j10_factory if role == RaesModelRole.J10 else self._c09_factory
            try:
                adapter = (
                    factory(spec, model_config)
                    if factory is not None
                    else self._default_adapter(role, spec, model_config)
                )
                load_fn = getattr(adapter, "_load", None)
                if callable(load_fn):
                    load_fn()
                if role == RaesModelRole.C09 and getattr(adapter, "_last_load_error", None):
                    raise ModelLoadError(
                        f"Failed to initialize C09 adapter: {adapter._last_load_error}"
                    )
            except ModelAdapterError as exc:
                slot.adapter = None
                slot.status_detail = (
                    "artifact_verification_failed"
                    if "verification" in str(exc).lower()
                    else "inference_failed"
                )
                slot.last_error = f"{type(exc).__name__} during {role.value} initialization"
                slot.last_exception = exc
                raise
            except Exception as exc:
                wrapped = ModelLoadError(
                    f"Failed to initialize {role.value} adapter",
                    context={"role": role.value},
                )
                wrapped.__cause__ = exc
                slot.adapter = None
                slot.status_detail = "inference_failed"
                slot.last_error = f"{type(exc).__name__} during {role.value} initialization"
                slot.last_exception = wrapped
                raise wrapped from exc

            # Runtime ready does NOT imply VALIDATED_FOR_PRODUCTION
            slot.adapter = adapter
            if model_config.production_activation_gate_passed and spec.production_validated:
                slot.readiness_state = RaesModelActivationState.VALIDATED_FOR_PRODUCTION
                slot.status_detail = "validated_for_production"
            else:
                slot.readiness_state = RaesModelActivationState.RUNTIME_SUPPORTED
                slot.status_detail = "runtime_ready"
            return adapter

    def get_j10_adapter(self, model_config: RaesModelConfig) -> Any:
        return self.get_adapter(RaesModelRole.J10, model_config)

    def get_c09_adapter(self, model_config: RaesModelConfig) -> Any:
        return self.get_adapter(RaesModelRole.C09, model_config)

    def record_inference_failure(self, role: RaesModelRole, exc: BaseException) -> None:
        """Record a sanitized inference failure without altering calibration/validation state."""
        slot = self._slots[role]
        with slot.lock:
            slot.status_detail = "inference_failed"
            slot.last_error = f"{type(exc).__name__}"

    def get_status(
        self, role: RaesModelRole, model_config: RaesModelConfig | None = None
    ) -> ModelRegistryStatus:
        slot = self._slots[role]
        with slot.lock:
            if model_config is not None:
                spec = model_config.j10 if role == RaesModelRole.J10 else model_config.c09
                if model_config.dev_disable_models or not spec.enabled:
                    return ModelRegistryStatus(
                        role=role,
                        readiness_state=RaesModelActivationState.CONFIGURED,
                        status_detail="disabled_by_config",
                        loaded=False,
                        production_validated=False,
                        manifest_sha256=slot.manifest_sha256,
                        last_error=None,
                    )
            return ModelRegistryStatus(
                role=role,
                readiness_state=slot.readiness_state,
                status_detail=slot.status_detail,
                loaded=slot.adapter is not None,
                production_validated=(
                    slot.readiness_state == RaesModelActivationState.VALIDATED_FOR_PRODUCTION
                ),
                manifest_sha256=slot.manifest_sha256,
                last_error=slot.last_error,
            )

    def reset(self, role: RaesModelRole | None = None) -> None:
        """Reset one or both model slots for deterministic test isolation."""
        roles = [role] if role is not None else [RaesModelRole.J10, RaesModelRole.C09]
        for r in roles:
            slot = self._slots[r]
            with slot.lock:
                slot.adapter = None
                slot.fingerprint = None
                slot.readiness_state = RaesModelActivationState.CONFIGURED
                slot.status_detail = "not_configured"
                slot.manifest_sha256 = None
                slot.last_error = None
                slot.last_exception = None


_GLOBAL_REGISTRY_LOCK = threading.Lock()
_GLOBAL_REGISTRY: RaesModelRegistry | None = None


def get_raes_model_registry() -> RaesModelRegistry:
    """Return the process-wide singleton RaesModelRegistry."""
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is not None:
        return _GLOBAL_REGISTRY
    with _GLOBAL_REGISTRY_LOCK:
        if _GLOBAL_REGISTRY is None:
            _GLOBAL_REGISTRY = RaesModelRegistry()
        return _GLOBAL_REGISTRY


def reset_raes_model_registry() -> None:
    """Reset the process-wide singleton registry (intended for test isolation)."""
    global _GLOBAL_REGISTRY
    with _GLOBAL_REGISTRY_LOCK:
        if _GLOBAL_REGISTRY is not None:
            _GLOBAL_REGISTRY.reset()
        _GLOBAL_REGISTRY = None
