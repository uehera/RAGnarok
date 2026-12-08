"""
Typed Security Enforcement Exception Hierarchy for RAES.

Distinguishes security enforcement failures from ordinary per-evidence policy
decisions (ADMITTED, REJECTED, ESCALATED, NOT_SELECTED) without exposing
sensitive document content, credentials, or internal database paths.
"""

from __future__ import annotations

from typing import Any


class RaesEnforcementError(Exception):
    """Base exception for failures preventing a valid RAES security outcome."""

    default_code: str = "RAES_ENFORCEMENT_ERROR"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code or self.default_code
        self.context: dict[str, Any] = dict(context) if context else {}


class RaesUnavailableError(RaesEnforcementError):
    """Raised when RAES initialization or a mandatory security component is unavailable."""

    default_code = "RAES_UNAVAILABLE"


class RaesPolicyFailureError(RaesEnforcementError):
    """Raised when security eligibility policy evaluation fails to produce a valid decision."""

    default_code = "RAES_POLICY_FAILURE"


class RaesFallbackBlockedError(RaesEnforcementError):
    """Raised when an unauthorized fallback attempts to replace required RAES enforcement."""

    default_code = "RAES_FALLBACK_BLOCKED"


class ModelAdapterError(RaesUnavailableError):
    """Base exception for RAES local neural model adapter and registry failures."""

    default_code = "RAES_MODEL_ADAPTER_ERROR"


class ModelLoadError(ModelAdapterError):
    """Raised when local model weights or configuration cannot be loaded safely."""

    default_code = "RAES_MODEL_LOAD_ERROR"


class ModelTokenizerError(ModelAdapterError):
    """Raised when tokenizer loading or tokenization fails."""

    default_code = "RAES_MODEL_TOKENIZER_ERROR"


class ModelInferenceError(ModelAdapterError):
    """Raised when model forward inference fails or times out."""

    default_code = "RAES_MODEL_INFERENCE_ERROR"


class ModelInvalidOutputError(ModelAdapterError):
    """Raised when model outputs have invalid shapes, non-finite values, or bad labels."""

    default_code = "RAES_MODEL_INVALID_OUTPUT"


class ModelUnsupportedBackendError(ModelAdapterError):
    """Raised when a configured model backend is not supported by the adapter."""

    default_code = "RAES_MODEL_UNSUPPORTED_BACKEND"


class ModelResourceError(ModelAdapterError):
    """Raised when model resource limits or thread controls are violated or exhausted."""

    default_code = "RAES_MODEL_RESOURCE_ERROR"
