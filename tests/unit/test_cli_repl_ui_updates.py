"""Tests for Stage 1-5 CLI, REPL, API, and Telemetry updates."""

from __future__ import annotations

from io import StringIO
from uuid import uuid4

from rich.console import Console
from typer.testing import CliRunner

from ragnarok.api.routes import QueryRequest
from ragnarok.cli.dev_shell import DevShellSession
from ragnarok.cli.main import app as cli_app
from ragnarok.cli.repl import ReplSession
from ragnarok.context.contract import AssembledContextPayload
from ragnarok.core.config import AppConfig
from ragnarok.core.telemetry import enrich_telemetry_with_gateway, format_raes_audit_summary
from ragnarok.gateway.contract import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GenerationGatewayResult,
)
from ragnarok.generation.contract import GenerationResponse, LatencyMetrics
from ragnarok.guardrails.contract import InputGuardDecision, format_guardrail_refusal


def test_cli_query_exposes_multi_hop_flag() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["query", "--help"])
    assert res.exit_code == 0
    assert "--multi-hop" in res.output


def test_repl_multihop_slash_command_toggles_state() -> None:
    buf = StringIO()
    session = ReplSession(console=Console(file=buf, force_terminal=False))
    assert session.multi_hop_enabled is False

    assert session.handle_slash_command("/multihop on") is True
    assert session.multi_hop_enabled is True

    assert session.handle_slash_command("/multihop off") is True
    assert session.multi_hop_enabled is False


def test_api_query_request_and_telemetry_snapshot_fields() -> None:
    req = QueryRequest(query="test", multi_hop=True)
    assert req.multi_hop is True

    cfg = AppConfig()
    item_id = uuid4()
    bundle = GatewayEvidenceBundle(
        query_id=uuid4(),
        context_payload=AssembledContextPayload(
            total_tokens=0,
            max_tokens_budget=4000,
            selected_parent_count=0,
            omitted_parent_count=0,
            assembled_context_text="",
            context_blocks=[],
        ),
        raes_verified=True,
        version_snapshot_hash="abcdef1234567890" * 4,
        items=[
            GatewayEvidenceItem(
                evidence_id=item_id,
                content_version=1,
                normalized_passage_hash="0" * 64,
                admitted=True,
                selected=True,
                version_valid=True,
            )
        ],
    )
    gw_res = GenerationGatewayResult(
        response=GenerationResponse(
            query="test",
            answer="ok [1]",
            model_used="mock",
            latency_metrics=LatencyMetrics(ttft_ms=1.0, total_duration_ms=2.0),
        ),
        mode="grounded_rag",
        verified_item_count=1,
        admitted_all=True,
        version_valid_all=True,
    )
    telemetry = enrich_telemetry_with_gateway(None, config=cfg, bundle=bundle, gw_res=gw_res)
    assert telemetry["snapshot_hash_prefix"] == "abcdef123456"
    assert telemetry["j10_enabled"] is False
    assert telemetry["c09_enabled"] is False
    summary = format_raes_audit_summary(telemetry)
    assert "snapshot=abcdef123456" in summary


def test_guardrail_refusal_forensics_accuracy_and_clean_formatting() -> None:
    t2 = InputGuardDecision(
        is_safe=False,
        is_topical=True,
        violation_type="injection",
        threat_rule="SEMANTIC_PROMPT_INJECTION",
        tier="tier2",
        latency_ms=42.5,
    )
    rendered = format_guardrail_refusal(t2)
    assert "🛡️" not in rendered
    assert "Sub-millisecond SLA" not in rendered
    assert "Semantic Guard Evaluation" in rendered
    assert "Database Contamination Rate (DCR) = 0.00%" in rendered
    assert "Defense Convergence Ratio" not in rendered


def test_repl_help_and_status_include_multihop_and_raes() -> None:
    buf = StringIO()
    session = ReplSession(console=Console(file=buf, force_terminal=False, width=120))
    session.print_help()
    session.handle_slash_command("/status")
    out = buf.getvalue()
    assert "/multihop" in out
    assert "/status" in out
    assert "Security Shield" in out
    assert "4-Way Guardrails" in out
    assert "Guardrail Gates" in out


def test_dev_shell_and_cli_raes_command() -> None:
    buf = StringIO()
    dev = DevShellSession(console=Console(file=buf, force_terminal=False, width=120))
    dev.print_banner()
    dev.print_help()
    assert dev.dispatch("raes") is True
    out = buf.getvalue()
    assert "--multi-hop" in out
    assert "raes" in out
    assert "RAES Evidence Governance" in out

    runner = CliRunner()
    res = runner.invoke(cli_app, ["raes"])
    assert res.exit_code == 0
    assert "RAES Governance Summary" in res.output


def test_cli_version_repl_source_and_dev_shell_flag_validation() -> None:
    """Verifies --version flag, ReplSession :q and /source <N>, and DevShell flag validation."""
    from ragnarok.context.contract import ContextBlock

    runner = CliRunner()
    ver = runner.invoke(cli_app, ["--version"])
    assert ver.exit_code == 0
    assert "RAGnarok v1.0.0" in ver.output

    buf = StringIO()
    session = ReplSession(console=Console(file=buf, force_terminal=False, width=120))
    assert session.handle_slash_command(":q") is False

    blk = ContextBlock(
        source_index=1,
        document_id=uuid4(),
        filename="cli_spec.md",
        parent_chunk_id=uuid4(),
        parent_index=0,
        heading_path=["CLI"],
        content="Detailed source text for /source 1 check.",
        token_count=7,
        best_child_rank=1,
    )
    session.last_context_payload = AssembledContextPayload(
        total_tokens=7,
        max_tokens_budget=4000,
        selected_parent_count=1,
        omitted_parent_count=0,
        assembled_context_text=blk.content,
        context_blocks=[blk],
    )
    assert session.handle_slash_command("/source 1") is True
    assert "Detailed source text for /source 1 check." in buf.getvalue()

    dev_buf = StringIO()
    dev = DevShellSession(console=Console(file=dev_buf, force_terminal=False, width=120))
    assert dev.dispatch("query hello --strategy bogus") is True
    assert "must be one of" in dev_buf.getvalue()
    assert dev.dispatch("query hello --budget abc") is True
    assert "must be an integer" in dev_buf.getvalue()
