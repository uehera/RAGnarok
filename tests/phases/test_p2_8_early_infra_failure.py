"""
Deterministic tests for P2.8 FAIL-CLOSED Early Infrastructure Failure Semantics (R-P2-01).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ragnarok.api.app import create_app
from ragnarok.cli.main import app as cli_app
from ragnarok.cli.repl import ReplSession
from ragnarok.core.config import AppConfig, RaesConfig, RaesSecurityMode, resolve_repo_path
from ragnarok.core.exceptions import RaesUnavailableError
from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
from ragnarok.storage.database import DatabasePool


@pytest.mark.parametrize(
    ("enabled", "mode", "allow_fallback", "expect_error"),
    [
        (True, RaesSecurityMode.NORMAL, False, True),
        (True, RaesSecurityMode.NORMAL, True, False),
        (True, RaesSecurityMode.RESTRICTED, False, True),
        (True, RaesSecurityMode.RESTRICTED, True, True),
        (True, RaesSecurityMode.FAIL_CLOSED, False, True),
        (True, RaesSecurityMode.FAIL_CLOSED, True, True),
        (False, RaesSecurityMode.NORMAL, False, False),
        (False, RaesSecurityMode.RESTRICTED, True, False),
        (False, RaesSecurityMode.FAIL_CLOSED, False, False),
    ],
)
def test_early_db_pool_failure_nine_row_matrix(
    enabled: bool,
    mode: RaesSecurityMode,
    allow_fallback: bool,
    expect_error: bool,
) -> None:
    """Verifies early get_db_pool() failure across all 9 mode/fallback combinations."""
    cfg = AppConfig(
        raes=RaesConfig(
            enabled=enabled,
            security_mode=mode,
            allow_fallback_on_error=allow_fallback,
        )
    )
    root_exc = RuntimeError("postgresql://admin:secret@db.internal/prod unavailable")
    with patch("ragnarok.retrieval.pipeline.get_db_pool", side_effect=root_exc):
        if expect_error:
            with pytest.raises(RaesUnavailableError) as exc_info:
                retrieve_and_assemble_context("What is DuckDB?", cfg)
            assert exc_info.value.code == "RAES_UNAVAILABLE"
            assert exc_info.value.__cause__ is root_exc
        else:
            payload, candidates, _ = retrieve_and_assemble_context("What is DuckDB?", cfg)
            assert candidates == []
            assert payload.gateway_bundle is None
            assert payload.raes_telemetry is not None
            expected_status = "FALLBACK_UNVERIFIED" if enabled else "NON_RAES"
            assert payload.raes_telemetry["enforcement_status"] == expected_status
            assert payload.raes_telemetry["raes_verified"] is False
            assert payload.raes_telemetry["assessor_statuses"] is None
            assert payload.raes_telemetry["admitted_count"] is None
            assert payload.raes_telemetry["registry_verification"] == "UNVERIFIED"


def test_legitimate_empty_retrieval_distinct_from_db_pool_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legitimate empty retrieval succeeds without raising RaesUnavailableError."""
    db_path = str(tmp_path / "empty_ok.duckdb")
    with DatabasePool(db_path=db_path) as pool:
        pool.init_schema(resolve_repo_path("scripts/init_schema.sql"))
    monkeypatch.setenv("DATABASE_URL", db_path)

    cfg = AppConfig(
        raes=RaesConfig(
            enabled=True,
            security_mode=RaesSecurityMode.FAIL_CLOSED,
            allow_fallback_on_error=False,
        )
    )
    with (
        patch("ragnarok.retrieval.pipeline.Path.exists", return_value=False),
        patch("ragnarok.retrieval.pipeline.ContextManagementService.from_config") as mock_ctx,
    ):
        from ragnarok.context.contract import AssembledContextPayload

        mock_ctx.return_value.build_context.return_value = AssembledContextPayload(
            total_tokens=0,
            max_tokens_budget=4000,
            selected_parent_count=0,
            omitted_parent_count=0,
            assembled_context_text="",
            provenance_map={},
        )
        payload, candidates, _ = retrieve_and_assemble_context("What is DuckDB?", cfg)
    assert candidates == []
    assert payload.gateway_bundle is None
    assert payload.raes_telemetry is None


def test_early_db_pool_failure_sanitized_and_blocks_generation_across_surfaces() -> None:
    """API /query, SSE /chat/stream, CLI query, and REPL block generation and sanitize canaries."""
    canary = "postgresql://canary_user:canary_pass@db.internal:5432/prod"
    cfg = AppConfig(
        raes=RaesConfig(
            enabled=True,
            security_mode=RaesSecurityMode.FAIL_CLOSED,
            allow_fallback_on_error=False,
        )
    )
    client = TestClient(create_app())

    with (
        patch("ragnarok.api.routes.load_config", return_value=cfg),
        patch("ragnarok.retrieval.pipeline.get_db_pool", side_effect=RuntimeError(canary)),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen,
    ):
        # 1. API /api/query -> 503 sanitized, no generation
        resp = client.post("/api/query", json={"query": "What is DuckDB?"})
        assert resp.status_code == 503
        assert canary not in resp.text
        assert "RAES_UNAVAILABLE" in resp.text
        assert not mock_gen.return_value.generate.called

        # 2. SSE /api/chat/stream -> sanitized terminal error, [DONE], no done event
        sse = client.post("/api/chat/stream", json={"query": "What is DuckDB?"})
        assert sse.status_code == 200
        assert canary not in sse.text
        assert '"type": "error"' in sse.text
        assert "RAES_UNAVAILABLE" in sse.text
        assert "data: [DONE]" in sse.text
        assert '"type": "done"' not in sse.text

    # 3. CLI query -> exit_code=1 sanitized
    runner = CliRunner()
    with (
        patch("ragnarok.core.config.load_config", return_value=cfg),
        patch("ragnarok.retrieval.pipeline.get_db_pool", side_effect=RuntimeError(canary)),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen_cli,
    ):
        res = runner.invoke(cli_app, ["query", "What is DuckDB?"])
        assert res.exit_code == 1
        assert canary not in res.output
        assert "RAES_UNAVAILABLE" in res.output
        assert not mock_gen_cli.return_value.generate.called

    # 4. REPL -> sanitized error, history unchanged, no generation
    with (
        patch("ragnarok.core.config.load_config", return_value=cfg),
        patch("ragnarok.retrieval.pipeline.get_db_pool", side_effect=RuntimeError(canary)),
        patch("ragnarok.gateway.service.GenerationService.from_config") as mock_gen_repl,
    ):
        session = ReplSession()
        with patch.object(session.console, "print") as mock_print:
            session.execute_query("What is DuckDB?")
            rendered = " ".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
            assert canary not in rendered
            assert "RAES_UNAVAILABLE" in rendered
            assert len(session.history) == 0
            assert not mock_gen_repl.return_value.generate.called
            assert isinstance(MagicMock(), MagicMock)
