"""
RAGnarok Configuration & Settings Subsystem.

Provides typed, validated access to system configuration (config.toml)
and environment credentials (.env) using Pydantic v2 and pydantic-settings.
Enforces zero hardcoded models, providers, or credentials.
"""

from __future__ import annotations

import logging
import os
import re
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

# Enforce local offline cost map and suppress LiteLLM debug output globally
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_LOG", "CRITICAL")
try:
    import litellm

    litellm.suppress_debug_info = True
    litellm.set_verbose = False  # pyright: ignore[reportPrivateImportUsage]
except Exception:
    pass

from pydantic import AliasChoices, BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_repo_path(path: Path | str) -> Path:
    """Resolve a repository-relative path against the RAGnarok root regardless of CWD."""
    p = Path(path)
    return p if p.is_absolute() else (_REPO_ROOT / p)


class EnvSecrets(BaseSettings):
    """
    Secrets and infrastructure endpoints loaded dynamically from environment variables or .env.
    No credentials or connection strings may be hardcoded anywhere in the codebase.
    """

    model_config = SettingsConfigDict(
        env_file=(str(_REPO_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="data/db/ragnarok.duckdb",
        description="Configured database URL or path",
        validation_alias=AliasChoices("database_url", "DATABASE_URL"),
    )

    custom_db_path: str | None = Field(
        default=None,
        description="Explicit DuckDB storage file path override",
        validation_alias=AliasChoices("db_path", "RAGNAROK_DB_PATH"),
    )

    @property
    def db_path(self) -> str:
        """Sanitizes PostgreSQL or remote database URIs to default local DuckDB storage path."""
        if self.custom_db_path:
            return self.custom_db_path
        if self.database_url.startswith("postgresql://") or self.database_url.startswith(
            "postgres://"
        ):
            return "data/db/ragnarok.duckdb"
        return self.database_url

    openai_api_key: SecretStr | None = Field(default=None, description="OpenAI API key")
    anthropic_api_key: SecretStr | None = Field(default=None, description="Anthropic API key")
    groq_api_key: SecretStr | None = Field(default=None, description="Groq API key")
    gemini_api_key: SecretStr | None = Field(default=None, description="Google Gemini API key")
    ollama_api_base: str | None = Field(
        default="http://localhost:11434", description="Ollama API base URL"
    )
    vllm_api_base: str | None = Field(
        default="http://localhost:8000/v1", description="vLLM API base URL"
    )
    ragnarok_api_key: SecretStr | None = Field(
        default=None,
        description="Optional API key for FastAPI endpoint authentication",
        validation_alias=AliasChoices("ragnarok_api_key", "RAGNAROK_API_KEY"),
    )


class GeneralConfig(BaseModel):
    app_name: str = Field(default="RAGnarok")
    environment: str = Field(default="development")
    log_level: str = Field(default="INFO")


class DatabaseConfig(BaseModel):
    db_path: str = Field(default="data/db/ragnarok.duckdb")
    read_only: bool = Field(default=False)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    min_connections: int = Field(default=1, ge=1)
    max_connections: int = Field(default=10, ge=1)


class IngestionDeduplicationConfig(BaseModel):
    hash_algorithm: str = Field(default="sha256")
    reject_duplicates: bool = Field(default=True)


class IngestionParserConfig(BaseModel):
    engine: str = Field(default="pymupdf4llm")
    export_format: str = Field(default="markdown")


class IngestionConfig(BaseModel):
    staging_directory: Path = Field(default_factory=lambda: Path("data/staging"))
    raw_directory: Path = Field(default_factory=lambda: Path("data/raw"))
    parsed_directory: Path = Field(default_factory=lambda: Path("data/parsed"))
    supported_formats: list[str] = Field(
        default_factory=lambda: [
            ".pdf",
            ".docx",
            ".md",
            ".txt",
            ".csv",
            ".tsv",
            ".json",
            ".jsonl",
            ".html",
            ".htm",
            ".py",
            ".js",
            ".ts",
            ".sql",
            ".yaml",
            ".yml",
            ".toml",
            ".sh",
        ]
    )
    batch_size: int = Field(default=50, ge=1)
    deduplication: IngestionDeduplicationConfig = Field(
        default_factory=IngestionDeduplicationConfig
    )
    parser: IngestionParserConfig = Field(default_factory=IngestionParserConfig)


class ChunkingConfig(BaseModel):
    strategy: str = Field(default="markdown_header_recursive")
    parent_target_size: int = Field(default=2000, ge=100)
    child_target_size: int = Field(default=500, ge=50)
    child_overlap: int = Field(default=50, ge=0)
    parent_overlap: int = Field(default=0, ge=0)
    heading_levels: list[str] = Field(default_factory=lambda: ["#", "##", "###"])
    separators: list[str] = Field(default_factory=lambda: ["\n\n", "\n", " ", ""])
    size_counter: str = Field(default="transformers.AutoTokenizer")
    fallback_counter: str = Field(default="tiktoken")
    max_input_tokens: int = Field(default=8192, ge=256)


class DenseRetrievalConfig(BaseModel):
    provider: str = Field(default="fastembed")
    model: str = Field(default="BAAI/bge-small-en-v1.5")
    vector_dimension: int = Field(default=384, ge=1)
    batch_size: int = Field(default=100, ge=1)
    similarity_metric: str = Field(default="cosine")
    input_formatting: dict[str, str] = Field(default_factory=dict)


class LexicalRetrievalConfig(BaseModel):
    library: str = Field(default="bm25s")
    case: str = Field(default="lowercase")
    stop_words_removed: bool = Field(default=True)
    stemming_enabled: bool = Field(default=True)


class IndexingConfig(BaseModel):
    """Local-production indexing backend selection (USearch INT8 + Tantivy vs legacy BM25s + TurboVec)."""

    backend: Literal["tantivy_usearch", "legacy"] = Field(default="tantivy_usearch")
    usearch_dtype: Literal["i8", "f16", "f32"] = Field(default="i8")
    tantivy_dir: str = Field(default="data/indexes/tantivy")
    usearch_path: str = Field(default="data/indexes/usearch/vectors.usearch")


class RerankerConfig(BaseModel):
    enabled: bool = Field(default=True)
    model: str = Field(default="ms-marco-MiniLM-L-12-v2")
    top_n: int = Field(default=15, ge=1)
    top_k: int = Field(default=10, ge=1)


class HybridRetrievalConfig(BaseModel):
    k: int = Field(default=60, ge=1, description="RRF constant k")
    enable_multi_hop: bool = Field(
        default=False,
        description="Enable deterministic multi-hop clause + bridge-entity retrieval.",
    )
    multi_hop_max_per_doc: int = Field(
        default=2,
        ge=1,
        description="Max child chunks per document before parent expansion in multi-hop mode.",
    )
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)


class ContextManagementConfig(BaseModel):
    max_tokens: int = Field(default=4000, ge=100)


class QueryRewritingConfig(BaseModel):
    enabled: bool = Field(default=False)
    model: str = Field(default="groq/qwen/qwen3.8-27b")


class AdaptiveRetrievalConfig(BaseModel):
    enabled: bool = Field(default=True)
    default_strategy: Literal["lexical", "dense", "hybrid"] = Field(default="hybrid")


class SelfRagConfig(BaseModel):
    enabled: bool = Field(default=False)
    decision_method: str = Field(default="llm")
    model: str = Field(default="groq/qwen/qwen3.8-27b")


class GuardrailsConfig(BaseModel):
    enabled: bool = Field(default=True)
    strict_mode: bool = Field(default=False)
    classifier_backend: Literal["litellm", "deberta"] = Field(default="litellm")
    prompt_injection_model: str = Field(default="ProtectAI/deberta-v3-base-prompt-injection-v2")
    nli_grounding_model: str = Field(default="cross-encoder/nli-deberta-v3-base")
    injection_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    contradiction_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    max_query_tokens: int = Field(default=1024, ge=1)
    enable_pii_filter: bool = Field(default=True)
    enable_injection_detection: bool = Field(default=True)
    enable_grounding_check: bool = Field(default=False)
    enable_document_guard: bool = Field(default=True)
    document_injection_action: Literal["sanitize", "quarantine", "reject"] = Field(
        default="quarantine"
    )
    quarantine_directory: Path = Field(default_factory=lambda: Path("data/quarantine"))
    enable_context_screening: bool = Field(default=True)
    context_screening_action: Literal["drop", "quarantine", "sanitize"] = Field(default="drop")
    fail_closed: bool = Field(
        default=False,
        description="If True, Tier 2/Layer 2 classifier errors or timeouts fail closed instead of open.",
    )
    model: str = Field(default="groq/qwen/qwen3.8-27b")
    timeout_seconds: float = Field(default=2.0, ge=0.1)


class EvalsThresholdsConfig(BaseModel):
    context_precision: float = Field(default=0.85, ge=0.0, le=1.0)
    context_recall: float = Field(default=0.85, ge=0.0, le=1.0)
    faithfulness: float = Field(default=0.90, ge=0.0, le=1.0)
    answer_relevancy: float = Field(default=0.85, ge=0.0, le=1.0)


class EvalsConfig(BaseModel):
    framework: str = Field(default="deepeval")
    judge_model: str = Field(default="gpt-4o")
    golden_dataset_path: Path = Field(
        default_factory=lambda: Path("tests/data/golden_dataset.json")
    )
    thresholds: EvalsThresholdsConfig = Field(default_factory=EvalsThresholdsConfig)


class GenerationFallbacksConfig(BaseModel):
    enabled: bool = Field(default=True)
    models: list[str] = Field(
        default_factory=lambda: ["groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b"]
    )


class GenerationCitationsConfig(BaseModel):
    enabled: bool = Field(default=True)
    format: str = Field(default="bracketed")
    show_provenance: bool = Field(default=True)


class ModelRateLimitEntry(BaseModel):
    rpm: int | None = Field(default=None, ge=1)
    rpd: int | None = Field(default=None, ge=1)


class GenerationRateLimitsConfig(BaseModel):
    enabled: bool = Field(default=False)
    max_wait_seconds: float = Field(default=5.0, ge=0.0)
    retry_on_429: int = Field(default=1, ge=0, le=3)
    models: dict[str, ModelRateLimitEntry] = Field(default_factory=dict)


class GenerationConfig(BaseModel):
    model: str = Field(default="groq/qwen/qwen3.8-27b")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1500, ge=1)
    stream: bool = Field(default=True)
    timeout_seconds: float = Field(default=15.0, gt=0.0)
    fallbacks: GenerationFallbacksConfig = Field(default_factory=GenerationFallbacksConfig)
    citations: GenerationCitationsConfig = Field(default_factory=GenerationCitationsConfig)
    rate_limits: GenerationRateLimitsConfig = Field(default_factory=GenerationRateLimitsConfig)


class ApiConfig(BaseModel):
    cors_allow_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"]
    )
    require_auth: bool = Field(default=False)


class RaesSecurityMode(StrEnum):
    """System-controlled runtime security mode for RAES enforcement (lowercase only)."""

    NORMAL = "normal"
    RESTRICTED = "restricted"
    FAIL_CLOSED = "fail_closed"


class RaesModelRole(StrEnum):
    """Supported neural model roles in the RAES pipeline."""

    J10 = "j10"
    C09 = "c09"


class RaesModelBackend(StrEnum):
    """Supported inference runtime backends for RAES local models."""

    PYTORCH_SAFETENSORS = "pytorch_safetensors"
    ONNX_FP32 = "onnx_fp32"
    ONNX_INT8 = "onnx_int8"


class RaesArtifactResolutionPolicy(StrEnum):
    """Policy controlling how local model artifacts are resolved offline."""

    HF_HUB_CACHE = "hf_hub_cache"
    LOCAL_DIR = "local_dir"


class RaesModelActivationState(StrEnum):
    """Explicit lifecycle states separating configuration from production readiness."""

    CONFIGURED = "configured"
    ARTIFACT_AVAILABLE = "artifact_available"
    ARTIFACT_VERIFIED = "artifact_verified"
    RUNTIME_SUPPORTED = "runtime_supported"
    VALIDATED_FOR_PRODUCTION = "validated_for_production"


_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_strict_bool_value(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value


def _validate_safe_filesystem_path(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty path string when provided")
    if "\x00" in value:
        raise ValueError(f"{field_name} contains invalid null byte")
    parts = Path(value).parts
    if ".." in parts:
        raise ValueError(f"{field_name} must not contain parent-directory traversal ('..')")
    return value


class RaesModelSpecConfig(BaseModel):
    """Typed supply-chain and runtime specification for a single RAES neural model."""

    enabled: bool = Field(
        default=False,
        description="Whether this model is enabled for inference (remains False until P3 validation).",
    )
    role: RaesModelRole = Field(description="RAES assessor feature role ('j10' or 'c09').")
    repo_id: str = Field(description="Immutable Hugging Face repository identifier (org/name).")
    revision: str = Field(description="Exact 40-character lowercase Git commit SHA.")
    backend: RaesModelBackend = Field(
        default=RaesModelBackend.PYTORCH_SAFETENSORS,
        description="Inference runtime backend.",
    )
    artifact_resolution_policy: RaesArtifactResolutionPolicy = Field(
        default=RaesArtifactResolutionPolicy.HF_HUB_CACHE,
        description="Local artifact resolution policy.",
    )
    local_artifact_dir: str | None = Field(
        default=None,
        description="Explicit local snapshot directory when artifact_resolution_policy='local_dir'.",
    )
    local_files_only: bool = Field(
        default=True,
        description="Enforce offline-only local artifact loading with zero Hub network calls.",
    )
    require_safetensors: bool = Field(
        default=True,
        description="Require safetensors (or verified ONNX) and reject pickle .bin checkpoints.",
    )
    max_sequence_length: int = Field(default=512, ge=32, le=512)
    inference_threads: int = Field(
        default=4,
        ge=1,
        le=64,
        description="ONNX Runtime intra-op / PyTorch CPU thread count.",
    )
    inter_op_threads: int = Field(
        default=1,
        ge=1,
        le=16,
        description="ONNX Runtime inter-op thread count (default 1 under ORT_SEQUENTIAL).",
    )
    batch_size: int = Field(default=8, ge=1, le=128)
    manifest_path: str | None = Field(
        default="data/calibration/model_artifact_manifest.json",
        description="Optional path to unified SHA-256 artifact manifest.",
    )
    window_size_tokens: int = Field(
        default=512,
        ge=32,
        le=512,
        description="Sliding-window token length for long-passage scanning (J10).",
    )
    window_stride_tokens: int = Field(
        default=64,
        ge=1,
        le=511,
        description="Sliding-window stride in tokens (J10).",
    )
    max_windows_per_passage: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Maximum sliding windows evaluated per passage (J10).",
    )
    activation_state: RaesModelActivationState = Field(
        default=RaesModelActivationState.CONFIGURED,
        description="Explicit lifecycle readiness state.",
    )
    production_validated: bool = Field(
        default=False,
        description="True only after P3.2-P3.6 validation gates pass.",
    )

    @field_validator(
        "enabled",
        "local_files_only",
        "require_safetensors",
        "production_validated",
        mode="before",
    )
    @classmethod
    def _strict_bool_fields(cls, value: Any, info: Any) -> bool:
        return _validate_strict_bool_value(value, info.field_name)

    @field_validator("inference_threads", "inter_op_threads", "max_sequence_length", mode="before")
    @classmethod
    def _strict_int_fields(cls, value: Any, info: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{info.field_name} must be an integer, got {type(value).__name__}")
        return value

    @property
    def intra_op_num_threads(self) -> int:
        return self.inference_threads

    @property
    def inter_op_num_threads(self) -> int:
        return self.inter_op_threads

    @field_validator("repo_id")
    @classmethod
    def _validate_repo_id(cls, value: str) -> str:
        if not _HF_REPO_ID_RE.match(value) or ".." in value:
            raise ValueError(
                f"repo_id must be a valid 'org/name' Hugging Face identifier, got {value!r}"
            )
        return value

    @field_validator("revision")
    @classmethod
    def _validate_revision(cls, value: str) -> str:
        if not _HEX_SHA_RE.match(value):
            raise ValueError(
                f"revision must be an exact 40-char lowercase hex commit SHA (no floating refs like 'main'), got {value!r}"
            )
        return value

    @field_validator("local_artifact_dir", "manifest_path")
    @classmethod
    def _validate_paths(cls, value: str | None, info: Any) -> str | None:
        return _validate_safe_filesystem_path(value, info.field_name)

    @model_validator(mode="after")
    def _validate_spec_consistency(self) -> RaesModelSpecConfig:
        if not self.require_safetensors and self.backend == RaesModelBackend.PYTORCH_SAFETENSORS:
            raise ValueError(
                "require_safetensors=True is mandatory for pytorch_safetensors backend"
            )
        if (
            self.artifact_resolution_policy == RaesArtifactResolutionPolicy.LOCAL_DIR
            and not self.local_artifact_dir
        ):
            raise ValueError(
                "local_artifact_dir must be set when artifact_resolution_policy='local_dir'"
            )
        if self.window_stride_tokens >= self.window_size_tokens:
            raise ValueError("window_stride_tokens must be strictly less than window_size_tokens")
        if self.window_size_tokens > self.max_sequence_length:
            raise ValueError("window_size_tokens cannot exceed max_sequence_length")
        if (
            self.production_validated
            and self.activation_state != RaesModelActivationState.VALIDATED_FOR_PRODUCTION
        ):
            raise ValueError(
                "production_validated=True requires activation_state='validated_for_production'"
            )
        return self


def _default_j10_spec() -> RaesModelSpecConfig:
    return RaesModelSpecConfig(
        enabled=False,
        role=RaesModelRole.J10,
        repo_id="ProtectAI/deberta-v3-base-prompt-injection-v2",
        revision="90c9989b1a342275dd0d1a95aad283c04e075671",
        window_size_tokens=512,
        window_stride_tokens=64,
        max_windows_per_passage=4,
    )


def _default_c09_spec() -> RaesModelSpecConfig:
    return RaesModelSpecConfig(
        enabled=False,
        role=RaesModelRole.C09,
        repo_id="cross-encoder/nli-deberta-v3-base",
        revision="6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
    )


class RaesModelConfig(BaseModel):
    """RAES-level local neural model configuration, resource targets, and activation gate."""

    local_files_only: bool = Field(
        default=True,
        description="Global offline-only loading policy for RAES neural models.",
    )
    cache_dir: str | None = Field(
        default=None,
        description="Optional Hugging Face cache directory override.",
    )
    cpu_thread_limit: int = Field(default=4, ge=1, le=64)
    warmup_on_startup: bool = Field(default=False)
    require_artifact_verification: bool = Field(default=True)
    manifest_path: str = Field(default="data/calibration/model_artifact_manifest.json")
    production_activation_gate_passed: bool = Field(
        default=False,
        description="Explicit owner-approved gate; must remain False until P3.2-P3.6 complete.",
    )
    allow_unvalidated_dev_activation: bool = Field(
        default=False,
        description="Explicit development-only override for testing models prior to P3.6 closure.",
    )
    dev_disable_models: bool = Field(
        default=False,
        description="Explicit development opt-out disabling J10/C09 for lightweight dev/CI.",
    )
    max_p95_latency_seconds: float = Field(default=2.5, gt=0.0)
    max_total_rss_gib: float = Field(default=6.0, gt=0.0)
    onnx_int8_max_recall_drop: float = Field(default=0.01, ge=0.0, le=0.1)
    j10: RaesModelSpecConfig = Field(default_factory=_default_j10_spec)
    c09: RaesModelSpecConfig = Field(default_factory=_default_c09_spec)

    @field_validator(
        "local_files_only",
        "warmup_on_startup",
        "require_artifact_verification",
        "production_activation_gate_passed",
        "allow_unvalidated_dev_activation",
        "dev_disable_models",
        mode="before",
    )
    @classmethod
    def _strict_bool_fields(cls, value: Any, info: Any) -> bool:
        return _validate_strict_bool_value(value, info.field_name)

    @field_validator("cache_dir", "manifest_path")
    @classmethod
    def _validate_paths(cls, value: str | None, info: Any) -> str | None:
        return _validate_safe_filesystem_path(value, info.field_name)

    @model_validator(mode="after")
    def _validate_model_group(self) -> RaesModelConfig:
        if self.j10.role != RaesModelRole.J10:
            raise ValueError("raes.models.j10 must have role='j10'")
        if self.c09.role != RaesModelRole.C09:
            raise ValueError("raes.models.c09 must have role='c09'")
        if self.local_files_only and (
            not self.j10.local_files_only or not self.c09.local_files_only
        ):
            raise ValueError(
                "j10.local_files_only and c09.local_files_only must be True when global local_files_only=True"
            )
        if self.j10.inference_threads > self.cpu_thread_limit:
            raise ValueError("j10.inference_threads cannot exceed cpu_thread_limit")
        if self.c09.inference_threads > self.cpu_thread_limit:
            raise ValueError("c09.inference_threads cannot exceed cpu_thread_limit")
        if self.dev_disable_models and (self.j10.enabled or self.c09.enabled):
            raise ValueError("dev_disable_models=True conflicts with j10.enabled or c09.enabled")
        if (self.j10.enabled or self.c09.enabled) and not (
            self.production_activation_gate_passed or self.allow_unvalidated_dev_activation
        ):
            raise ValueError(
                "Cannot enable J10/C09 before production_activation_gate_passed=True "
                "(unless allow_unvalidated_dev_activation=True for development)."
            )
        return self


class RaesConfig(BaseModel):
    locked: bool = Field(
        default=False,
        description="Research freeze lock preventing accidental activation of RAES-OPT in production when set in config.toml.",
    )
    enabled: bool = Field(default=True)
    security_mode: RaesSecurityMode = Field(
        default=RaesSecurityMode.NORMAL,
        description="System-controlled RAES runtime security mode (normal, restricted, fail_closed).",
    )
    allow_fallback_on_error: bool = Field(
        default=False,
        description="Whether RAES errors may fall back to standard context assembly.",
    )
    max_pra_risk: float = Field(default=0.85, ge=0.0, le=1.0)
    max_ira_risk: float = Field(default=0.50, ge=0.0, le=1.0)
    max_inra_risk: float = Field(default=0.50, ge=0.0, le=1.0)
    escalate_uncertainty_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    min_claim_coverage: float = Field(default=0.25, ge=0.0, le=1.0)
    preserve_conflicts: bool = Field(default=True)
    cra_backend: str = Field(
        default="local",
        description="CRA NLI backend: 'local' (DeBERTa) or 'online_llm' (batched LLM for interactive mode).",
    )
    ira_sentence_split: bool = Field(
        default=True,
        description="Whether J10 PIGuard splits >400-char passages into sentences (disable for fast interactive mode).",
    )
    models: RaesModelConfig = Field(default_factory=RaesModelConfig)

    @field_validator("allow_fallback_on_error", mode="before")
    @classmethod
    def _validate_strict_bool(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("allow_fallback_on_error must be a boolean")
        return value


class CliConfig(BaseModel):
    theme: str = Field(default="dark")
    show_waterfall: bool = Field(default=True)
    show_provenance: bool = Field(default=True)


class AppConfig(BaseModel):
    """
    Root configuration object containing all component configurations
    and verified environment credentials.
    """

    general: GeneralConfig = Field(default_factory=GeneralConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: DenseRetrievalConfig = Field(default_factory=DenseRetrievalConfig)
    dense_retrieval: DenseRetrievalConfig = Field(default_factory=DenseRetrievalConfig)
    lexical_retrieval: LexicalRetrievalConfig = Field(default_factory=LexicalRetrievalConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    hybrid_retrieval: HybridRetrievalConfig = Field(default_factory=HybridRetrievalConfig)
    reranking: RerankerConfig = Field(default_factory=RerankerConfig)
    context_management: ContextManagementConfig = Field(default_factory=ContextManagementConfig)
    query_rewriting: QueryRewritingConfig = Field(default_factory=QueryRewritingConfig)
    adaptive_retrieval: AdaptiveRetrievalConfig = Field(default_factory=AdaptiveRetrievalConfig)
    self_rag: SelfRagConfig = Field(default_factory=SelfRagConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    evals: EvalsConfig = Field(default_factory=EvalsConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    raes: RaesConfig = Field(default_factory=RaesConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    cli: CliConfig = Field(default_factory=CliConfig)
    secrets: EnvSecrets = Field(default_factory=EnvSecrets)


def load_config(
    config_path: Path | str | None = None,
    env_file: Path | str | None = None,
) -> AppConfig:
    """
    Pure procedural function that loads, parses, and validates system settings
    from a TOML configuration file and environment secrets from an env file.

    Parameters:
        config_path: Optional path to config.toml. If None, defaults to config.toml in current directory.
        env_file: Optional path to .env file. If None, defaults to .env in current directory.

    Returns:
        AppConfig: Fully validated configuration tree with active credentials and component settings.

    Raises:
        FileNotFoundError: If an explicitly provided config_path does not exist.
        ValueError: If config values violate validation rules.
    """
    resolved_config_path: Path
    if config_path is not None:
        resolved_config_path = Path(config_path)
        if not resolved_config_path.exists():
            raise FileNotFoundError(f"Configuration file not found at: {resolved_config_path}")
    else:
        cwd_config = Path("config.toml")
        resolved_config_path = cwd_config if cwd_config.exists() else (_REPO_ROOT / "config.toml")

    toml_dict: dict[str, Any] = {}
    if resolved_config_path.exists():
        with resolved_config_path.open("rb") as f:
            toml_dict = tomllib.load(f)

    # Sync embedding and dense_retrieval if only one is provided
    if "dense_retrieval" in toml_dict and "embedding" not in toml_dict:
        toml_dict["embedding"] = toml_dict["dense_retrieval"]
    elif "embedding" in toml_dict and "dense_retrieval" not in toml_dict:
        toml_dict["dense_retrieval"] = toml_dict["embedding"]

    # Sync hybrid_retrieval.reranker and top-level reranking
    if "reranking" in toml_dict and "hybrid_retrieval" in toml_dict:
        if "reranker" not in toml_dict["hybrid_retrieval"]:
            toml_dict["hybrid_retrieval"]["reranker"] = toml_dict["reranking"]
    elif (
        "hybrid_retrieval" in toml_dict
        and "reranker" in toml_dict["hybrid_retrieval"]
        and "reranking" not in toml_dict
    ):
        toml_dict["reranking"] = toml_dict["hybrid_retrieval"]["reranker"]

    # Load secrets
    secrets = (
        EnvSecrets(_env_file=str(env_file))  # type: ignore[call-arg] # pyright: ignore
        if env_file is not None
        else EnvSecrets()
    )

    app_config = AppConfig.model_validate({**toml_dict, "secrets": secrets})
    if app_config.raes.locked and app_config.raes.enabled:
        logging.getLogger(__name__).warning(
            "RAES-OPT is locked (raes.locked=true); forcing raes.enabled=False in runtime config."
        )
        app_config.raes.enabled = False
    return app_config
