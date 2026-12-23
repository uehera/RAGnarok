"""
Unit tests for RAGnarok configuration and settings subsystem.
Validates dynamic config loading, environment secret parsing, schema constraints,
and error handling for missing or invalid settings.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ragnarok.core.config import (
    AppConfig,
    DatabaseConfig,
    GenerationConfig,
    RaesConfig,
    RaesSecurityMode,
    load_config,
    resolve_repo_path,
)


def test_default_config_loading() -> None:
    """Verifies that config.toml loads cleanly with all expected sections."""
    config = load_config()
    assert isinstance(config, AppConfig)
    assert config.general.app_name == "RAGnarok"
    assert config.database.min_connections >= 1
    assert config.chunking.parent_target_size > config.chunking.child_target_size
    assert config.dense_retrieval.vector_dimension == 384
    assert config.hybrid_retrieval.k == 60
    assert config.hybrid_retrieval.reranker.enabled is True
    assert config.context_management.max_tokens == 4000
    assert config.generation.temperature <= 0.2  # Grounding invariant
    assert len(config.generation.fallbacks.models) > 0


def test_custom_toml_loading(tmp_path: Path) -> None:
    """Verifies loading from an explicit custom TOML file."""
    custom_toml = tmp_path / "custom_config.toml"
    custom_toml.write_text(
        """
[general]
app_name = "CustomRAG"
environment = "staging"

[chunking]
parent_target_size = 1500
child_target_size = 300

[dense_retrieval]
provider = "sentence-transformers"
model = "custom-embed-model"
vector_dimension = 768

[generation]
model = "custom-llm"
temperature = 0.05
max_tokens = 2000
""",
        encoding="utf-8",
    )

    config = load_config(config_path=custom_toml)
    assert config.general.app_name == "CustomRAG"
    assert config.general.environment == "staging"
    assert config.chunking.parent_target_size == 1500
    assert config.chunking.child_target_size == 300
    assert config.dense_retrieval.model == "custom-embed-model"
    assert config.dense_retrieval.vector_dimension == 768
    # Dense retrieval and embedding sync check
    assert config.embedding.model == "custom-embed-model"
    assert config.generation.temperature == 0.05


def test_nonexistent_config_raises_error(tmp_path: Path) -> None:
    """Verifies that an explicit nonexistent path raises FileNotFoundError."""
    missing_file = tmp_path / "does_not_exist.toml"
    with pytest.raises(FileNotFoundError):
        load_config(config_path=missing_file)


def test_invalid_settings_validation_errors() -> None:
    """Verifies that out-of-bound settings trigger Pydantic validation errors."""
    with pytest.raises(ValidationError):
        DatabaseConfig.model_validate({"min_connections": 0})  # ge=1 required

    with pytest.raises(ValidationError):
        GenerationConfig.model_validate({"temperature": 2.5})  # le=2.0 required


def test_env_secrets_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that secrets are loaded dynamically from an env file with zero hardcoded values."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    custom_env = tmp_path / ".custom_env"
    custom_env.write_text(
        """
DATABASE_URL="postgresql://custom_user:custom_pass@localhost:5433/custom_db"
OPENAI_API_KEY="sk-test-secret-key-12345"
GROQ_API_KEY="gsk-test-groq-key-67890"
""",
        encoding="utf-8",
    )

    config = load_config(env_file=custom_env)
    assert (
        config.secrets.database_url
        == "postgresql://custom_user:custom_pass@localhost:5433/custom_db"
    )
    assert config.secrets.openai_api_key is not None
    assert config.secrets.openai_api_key.get_secret_value() == "sk-test-secret-key-12345"
    assert config.secrets.groq_api_key is not None
    assert config.secrets.groq_api_key.get_secret_value() == "gsk-test-groq-key-67890"


def test_cwd_independent_config_and_api_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies config and API resource paths resolve identically from outside the repo root."""
    from ragnarok.api.routes import get_stats

    expected_quarantine = resolve_repo_path("data/quarantine")
    monkeypatch.chdir(tmp_path)

    cfg = load_config()
    assert cfg.embedding.model == cfg.dense_retrieval.model == "BAAI/bge-small-en-v1.5"
    assert cfg.hybrid_retrieval.reranker.model == cfg.reranking.model == "ms-marco-TinyBERT-L-2-v2"
    assert resolve_repo_path(cfg.guardrails.quarantine_directory) == expected_quarantine
    stats = get_stats()
    assert stats["status"] == "online"


@pytest.mark.parametrize(
    ("raw_mode", "expected_mode"),
    [
        ("normal", RaesSecurityMode.NORMAL),
        ("restricted", RaesSecurityMode.RESTRICTED),
        ("fail_closed", RaesSecurityMode.FAIL_CLOSED),
    ],
)
def test_raes_security_mode_valid_values_and_serialization(
    raw_mode: str, expected_mode: RaesSecurityMode
) -> None:
    """Verifies valid RaesSecurityMode values, deserialization, and lowercase serialization."""
    cfg = RaesConfig.model_validate({"security_mode": raw_mode})
    assert cfg.security_mode is expected_mode
    assert cfg.security_mode.value == raw_mode
    assert cfg.model_dump(mode="json")["security_mode"] == raw_mode


@pytest.mark.parametrize(
    "invalid_mode", ["NORMAL", "Normal", "Restricted", "FAIL_CLOSED", "open", ""]
)
def test_raes_security_mode_rejects_invalid_or_non_lowercase(invalid_mode: str) -> None:
    """Verifies invalid values and non-canonical case are rejected deterministically."""
    with pytest.raises(ValidationError):
        RaesConfig.model_validate({"security_mode": invalid_mode})


def test_raes_config_defaults_and_backward_compatibility(tmp_path: Path) -> None:
    """Verifies default security_mode/allow_fallback_on_error and loading without [raes] fields."""
    default_cfg = load_config()
    assert default_cfg.raes.security_mode == RaesSecurityMode.NORMAL
    assert default_cfg.raes.allow_fallback_on_error is False

    legacy_toml = tmp_path / "legacy_config.toml"
    legacy_toml.write_text(
        """
[raes]
enabled = true
max_pra_risk = 0.80
""",
        encoding="utf-8",
    )
    loaded = load_config(config_path=legacy_toml)
    assert loaded.raes.enabled is True
    assert loaded.raes.max_pra_risk == 0.80
    assert loaded.raes.security_mode == RaesSecurityMode.NORMAL
    assert loaded.raes.allow_fallback_on_error is False


def test_raes_config_explicit_values_and_invalid_boolean_rejected() -> None:
    """Verifies explicit valid values and deterministic rejection of non-boolean fallback flags."""
    explicit = RaesConfig.model_validate(
        {"security_mode": "fail_closed", "allow_fallback_on_error": True}
    )
    assert explicit.security_mode == RaesSecurityMode.FAIL_CLOSED
    assert explicit.allow_fallback_on_error is True

    for bad_bool in ("false", "true", "yes", 1, 0):
        with pytest.raises(ValidationError):
            RaesConfig.model_validate({"allow_fallback_on_error": bad_bool})
