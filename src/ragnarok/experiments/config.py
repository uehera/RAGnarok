"""
Centralized Experiment Configuration for RAGnarok (Mission B2).

Provides explicit, validated, serializable, and fingerprinted experiment
configurations so EXP-01 through EXP-05 can be executed reproducibly and
configuration drift between runs is immediately detectable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ragnarok.core.config import AppConfig
from ragnarok.experiments.isolation import (
    EXPERIMENT_CONFIG_MATRIX,
    ExperimentConfigSpec,
    get_experiment_config_spec,
)

SECRET_ENV_SUBSTRINGS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "AUTH", "PASS")


def filter_safe_environment_metadata(env: dict[str, str]) -> dict[str, str]:
    """Return a sorted copy of environment metadata excluding secret-like keys."""
    safe: dict[str, str] = {}
    for key in sorted(env):
        upper = key.upper()
        if any(marker in upper for marker in SECRET_ENV_SUBSTRINGS):
            continue
        safe[key] = str(env[key])
    return safe


class RetrievalExperimentConfig(BaseModel):
    """Explicit retrieval hyperparameters for an experiment run."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["hybrid_rrf_rerank", "hybrid", "dense", "lexical"] = "hybrid_rrf_rerank"
    top_k_lexical: int = Field(default=30, ge=1, le=1000)
    top_k_dense: int = Field(default=30, ge=1, le=1000)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    rerank_enabled: bool = True
    rerank_top_n: int = Field(default=15, ge=1, le=500)
    rerank_top_k: int = Field(default=10, ge=1, le=500)


class ExperimentRunConfig(BaseModel):
    """Canonical, fingerprinted configuration for a single experiment run."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=2)
    config_version: str = Field(default="2.0.0", min_length=1)
    configuration_id: str = Field(min_length=2)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    dataset_split: Literal["train", "calibration", "dev", "test"] = "test"
    retrieval: RetrievalExperimentConfig = Field(default_factory=RetrievalExperimentConfig)
    raes: ExperimentConfigSpec
    token_budget: int = Field(default=4000, ge=1, le=200_000)
    metrics: list[str] = Field(
        default_factory=lambda: ["recall@10", "ndcg@10", "mrr"], min_length=1
    )
    output_dir: Path | None = None
    environment_metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("experiment_id")
    @classmethod
    def _validate_experiment_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or "/" in stripped or "\\" in stripped or ".." in stripped:
            raise ValueError("experiment_id must be non-empty and must not contain path separators")
        return stripped

    @field_validator("configuration_id")
    @classmethod
    def _validate_configuration_id(cls, value: str) -> str:
        if value not in EXPERIMENT_CONFIG_MATRIX:
            valid = ", ".join(sorted(EXPERIMENT_CONFIG_MATRIX))
            raise ValueError(f"Unknown configuration_id '{value}'. Valid values: {valid}")
        return value

    @field_validator("metrics")
    @classmethod
    def _validate_metrics(cls, value: list[str]) -> list[str]:
        cleaned = [m.strip() for m in value if m and m.strip()]
        if not cleaned:
            raise ValueError("metrics must contain at least one non-empty metric name")
        return cleaned

    @field_validator("output_dir")
    @classmethod
    def _validate_output_dir(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        if ".." in value.parts:
            raise ValueError("output_dir must not contain '..' path traversal")
        return value

    @field_validator("environment_metadata")
    @classmethod
    def _sanitize_env_metadata(cls, value: dict[str, str]) -> dict[str, str]:
        return filter_safe_environment_metadata(value)

    @classmethod
    def from_app_config(
        cls,
        *,
        experiment_id: str,
        configuration_id: str,
        dataset_id: str,
        dataset_version: str,
        app_config: AppConfig | None = None,
        seed: int = 42,
        dataset_split: Literal["train", "calibration", "dev", "test"] = "test",
        metrics: list[str] | None = None,
        output_dir: Path | str | None = None,
        environment_metadata: dict[str, str] | None = None,
    ) -> ExperimentRunConfig:
        """Build an explicit ExperimentRunConfig from AppConfig and EXPERIMENT_CONFIG_MATRIX."""
        spec = get_experiment_config_spec(configuration_id)
        _mode_map: dict[str, Literal["hybrid_rrf_rerank", "hybrid", "dense", "lexical"]] = {
            "hybrid_rrf_rerank": "hybrid_rrf_rerank",
            "hybrid": "hybrid",
            "dense": "dense",
            "lexical": "lexical",
        }
        mode = _mode_map.get(spec.retrieval_mode, "hybrid_rrf_rerank")
        retrieval = RetrievalExperimentConfig(
            mode=mode,
            rerank_enabled=app_config.reranking.enabled if app_config else True,
            rerank_top_n=app_config.reranking.top_n if app_config else 15,
            rerank_top_k=app_config.reranking.top_k if app_config else 10,
        )
        return cls(
            experiment_id=experiment_id,
            configuration_id=configuration_id,
            seed=seed,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            dataset_split=dataset_split,
            retrieval=retrieval,
            raes=spec,
            token_budget=spec.token_budget,
            metrics=metrics or ["recall@10", "ndcg@10", "mrr"],
            output_dir=Path(output_dir) if output_dir is not None else None,
            environment_metadata=environment_metadata or {},
        )

    def to_canonical_dict(self) -> dict[str, Any]:
        """Serialize configuration to a deterministic JSON-compatible dictionary."""
        raw = self.model_dump(mode="json")
        if self.output_dir is not None:
            raw["output_dir"] = self.output_dir.as_posix()
        return raw

    def to_canonical_json(self, indent: int | None = None) -> str:
        """Serialize configuration to canonical JSON with sorted keys."""
        return json.dumps(
            self.to_canonical_dict(),
            sort_keys=True,
            separators=(",", ":") if indent is None else None,
            indent=indent,
            allow_nan=False,
        )

    def fingerprint(self) -> str:
        """Return a deterministic SHA-256 fingerprint of this configuration."""
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()

    def diff(self, other: ExperimentRunConfig) -> dict[str, tuple[Any, Any]]:
        """Detect field-level differences between two ExperimentRunConfig instances."""
        left = self.to_canonical_dict()
        right = other.to_canonical_dict()
        changes: dict[str, tuple[Any, Any]] = {}
        for key in sorted(set(left) | set(right)):
            if left.get(key) != right.get(key):
                changes[key] = (left.get(key), right.get(key))
        return changes
