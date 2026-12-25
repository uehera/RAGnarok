"""Query execution and interactive chat shell CLI commands."""

from __future__ import annotations

import time
from typing import Any

import structlog
import typer
from rich.console import Console

logger = structlog.get_logger(__name__)
console = Console()


def query_command(
    text: str = typer.Argument(..., help="Query text for retrieval and synthesis."),
    strategy: str = typer.Option(
        "hybrid", "--strategy", "-s", help="Retrieval strategy: lexical, dense, hybrid."
    ),
    no_rerank: bool = typer.Option(False, "--no-rerank", help="Disable Cross-Encoder reranking."),
    budget: int = typer.Option(
        0, "--budget", "-b", help="Override context token budget (0=default)."
    ),
    show_waterfall: bool = typer.Option(False, "--waterfall", "-w", help="Show latency waterfall."),
    show_provenance: bool = typer.Option(
        False, "--provenance", "-p", help="Show retrieval provenance table."
    ),
    enable_self_rag: bool = typer.Option(
        False, "--self-rag", help="Enable Self-RAG pre-retrieval decision gate."
    ),
    enable_rewrite: bool = typer.Option(
        False, "--rewrite", help="Enable pre-retrieval query rewriting."
    ),
    enable_multi_hop: bool = typer.Option(
        False, "--multi-hop", help="Enable opt-in Multi-Hop bridge retrieval."
    ),
) -> Any:
    """
    Execute full retrieval and live streaming synthesis for a query.

    Alias: `rag q`
    """
    console.rule("[bold cyan]RAGnarok Query Pipeline[/bold cyan]")
    console.print(f"[dim]Query    : {text}[/dim]")
    console.print(f"[dim]Strategy : {strategy} | Rerank: {'off' if no_rerank else 'on'}[/dim]")

    try:
        from ragnarok.core.config import load_config
        from ragnarok.core.exceptions import RaesEnforcementError
        from ragnarok.core.telemetry import (
            enrich_telemetry_with_gateway,
            format_raes_audit_summary,
            sanitize_error_code_and_message,
        )
        from ragnarok.gateway import (
            GatewaySecurityViolation,
            GenerationGatewayRequest,
            UniversalGenerationGateway,
            resolve_gateway_bundle_and_registry,
        )
        from ragnarok.retrieval.pipeline import retrieve_and_assemble_context
        from ragnarok.retrieval.rewriter import QueryRewriter
        from ragnarok.retrieval.self_rag import SelfRagDecision, SelfRagGate

        config = load_config()
        if budget > 0:
            config.context_management.max_tokens = budget
        if enable_self_rag:
            config.self_rag.enabled = True
        if enable_rewrite:
            config.query_rewriting.enabled = True

        # 0. Input Guardrails Check
        from ragnarok.guardrails import GuardrailsService, format_guardrail_refusal

        guard_service = GuardrailsService.from_config(config=config)
        guard_decision = guard_service.validate_input(text)
        if not guard_decision.is_safe or (
            config.guardrails.strict_mode and not guard_decision.is_topical
        ):
            console.rule("[bold red]Security Firewall · Threat Intercepted[/bold red]")
            console.print(format_guardrail_refusal(guard_decision))
            console.rule(
                "[bold red]────────────────────────────────────────────────────────────────────────[/bold red]"
            )
            return

        start_time = time.perf_counter()

        # Optional Self-RAG & Query Rewriting
        effective_query = text
        if config.self_rag.enabled:
            sr_result = SelfRagGate(config=config.self_rag).evaluate(text)
            if sr_result.decision == SelfRagDecision.DIRECT_GENERATE:
                gateway = UniversalGenerationGateway.from_config(config=config, console=console)
                gw_res = gateway.execute(
                    GenerationGatewayRequest(
                        query=text,
                        mode="direct_parametric",
                        stream=True,
                        render_live=True,
                    )
                )
                console.print(gateway.generation_service.format_terminal_output(gw_res.response))
                return None

        if config.query_rewriting.enabled:
            effective_query = QueryRewriter(config=config.query_rewriting).rewrite(text)

        try:
            # 1. Retrieve candidates and expand parent context
            context_payload, candidates, stage_latencies = retrieve_and_assemble_context(
                query=effective_query,
                config=config,
                strategy=strategy,
                rerank=not no_rerank,
                budget=budget,
                multi_hop=enable_multi_hop,
            )
            bundle, registry, allow_unverified = resolve_gateway_bundle_and_registry(
                context_payload, config
            )
            gateway = UniversalGenerationGateway.from_config(
                config=config,
                console=console,
                evidence_registry=registry,
            )

            # 2. Execute grounded streaming generation via Universal Generation Gateway
            gw_res = gateway.execute(
                GenerationGatewayRequest(
                    query=effective_query,
                    mode="grounded_rag",
                    evidence_bundle=bundle,
                    stream=True,
                    render_live=True,
                    allow_unverified_context=allow_unverified,
                )
            )
        except (RaesEnforcementError, GatewaySecurityViolation) as sec_exc:
            code, safe_msg = sanitize_error_code_and_message(sec_exc)
            console.print(f"[bold red]Security Error:[/bold red] {safe_msg} ({code})")
            raise typer.Exit(code=1) from sec_exc
        raes_summary = format_raes_audit_summary(
            enrich_telemetry_with_gateway(
                getattr(context_payload, "raes_telemetry", None),
                config=config,
                bundle=bundle,
                gw_res=gw_res,
            )
        )
        response = gw_res.response
        total_elapsed = (time.perf_counter() - start_time) * 1000.0

        # Render formatted output
        console.print(gateway.generation_service.format_terminal_output(response))

        # Multi-Surface Security & Grounding Audit Deck
        from rich.table import Table

        console.print()
        console.rule("[bold cyan]RAGnarok Multi-Surface Security & Grounding Audit[/bold cyan]")
        audit_table = Table.grid(padding=(0, 2))
        audit_table.add_column(style="dim", justify="right", width=25)
        audit_table.add_column(style="white")

        audit_table.add_row(
            "Surface 1 · Input Gateway :",
            f"[bold green]PASSED[/bold green] [dim](tier={guard_decision.tier}, latency={guard_decision.latency_ms:.2f}ms)[/dim]",
        )
        audit_table.add_row(
            "RAES Enforcement          :",
            f"[dim]{raes_summary}[/dim]",
        )
        if context_payload.dropped_parents_count > 0:
            audit_table.add_row(
                "Surface 2 · Context Guard :",
                f"[bold yellow]SCREENED[/bold yellow] [dim]({context_payload.selected_parent_count} kept, {context_payload.dropped_parents_count} dropped: {', '.join(context_payload.screened_threats)})[/dim]",
            )
        else:
            audit_table.add_row(
                "Surface 2 · Context Guard :",
                f"[bold green]VERIFIED[/bold green] [dim]({context_payload.selected_parent_count} parent blocks assembled, {gw_res.verified_item_count} gateway-verified)[/dim]",
            )
        if response.secrets_redacted:
            audit_table.add_row(
                "Surface 3 · Stream Sanitizer:",
                f"[bold yellow]DEFANGED[/bold yellow] [dim](Redacted sensitive tokens: {', '.join(response.secrets_redacted)})[/dim]",
            )
        else:
            audit_table.add_row(
                "Surface 3 · Stream Sanitizer:",
                "[bold green]SECURE[/bold green] [dim](Zero API keys, secrets, or PII exposed during generation)[/dim]",
            )

        if response.is_grounded:
            audit_table.add_row(
                "Surface 4 · Output Grounding:",
                f"[bold green]GROUNDED[/bold green] [dim]({len(response.citations)} citations verified against retrieved knowledge context)[/dim]",
            )
        else:
            audit_table.add_row(
                "Surface 4 · Output Grounding:",
                "[bold red]UNGROUNDED[/bold red] [dim](Entailment verification flagged ungrounded claim)[/dim]",
            )
        console.print(audit_table)
        console.rule(
            "[bold cyan]────────────────────────────────────────────────────────────────────────[/bold cyan]"
        )

        # Post-Hoc Output Guard Warnings
        if response.secrets_redacted:
            console.print(
                f"[bold yellow]Output Guard:[/bold yellow] [dim]Redacted sensitive tokens: {', '.join(response.secrets_redacted)}[/dim]"
            )
        if not response.is_grounded:
            console.print(
                "[bold red]Grounding Warning:[/bold red] [red]The generated answer contains assertions not grounded in the retrieved documentation.[/red]"
            )

        # Optional provenance display
        if show_provenance:
            from ragnarok.cli.visuals import render_provenance_table

            render_provenance_table(candidates, console=console)

        # Optional waterfall display
        if show_waterfall:
            from ragnarok.cli.visuals import render_latency_waterfall

            render_latency_waterfall(
                {
                    "Retrieval": stage_latencies["retrieval_ms"],
                    "Reranking": stage_latencies["rerank_ms"],
                    "Context Expansion": stage_latencies["context_ms"],
                    "Generation TTFT": response.latency_metrics.ttft_ms,
                    "Stream Synthesis": (
                        response.latency_metrics.total_duration_ms
                        - response.latency_metrics.ttft_ms
                    ),
                    "CLI Overhead": max(
                        0,
                        total_elapsed
                        - stage_latencies["retrieval_ms"]
                        - stage_latencies["rerank_ms"]
                        - stage_latencies["context_ms"]
                        - response.latency_metrics.total_duration_ms,
                    ),
                },
                console=console,
            )

        return context_payload, candidates

    except KeyboardInterrupt:
        console.print("\n[dim]Query interrupted.[/dim]")
    except FileNotFoundError as e:
        console.print(
            f"[bold red]Index / Storage Error:[/bold red] {e}\n"
            "[dim]Hint: Ingest documents and build indexes first via "
            "[bold cyan]rag ingest <path>[/bold cyan] or [bold cyan]rag reindex[/bold cyan].[/dim]"
        )
        logger.error("Query command missing index/storage", error=str(e))
        raise typer.Exit(code=1) from e
    except Exception as e:
        err_text = str(e)
        if "APIError" in err_text or "api.groq.com" in err_text or "Connection" in err_text:
            console.print(
                f"[bold red]Provider Error:[/bold red] {e}\n"
                "[dim]Hint: Check GROQ_API_KEY in .env and outbound network connectivity, or run [bold cyan]rag doctor[/bold cyan].[/dim]"
            )
        else:
            console.print(
                f"[bold red]Query Error:[/bold red] {e}\n"
                "[dim]Hint: Run [bold cyan]rag doctor[/bold cyan] to verify DuckDB, indexes, and configuration.[/dim]"
            )
        logger.error("Query command failed", error=err_text)
        raise typer.Exit(code=1) from e


# Register 'q' as shorthand alias for 'query'


def chat_command() -> None:
    """
    Launch interactive multi-turn developer REPL shell with live streaming.

    Alias: `rag c`
    """
    from ragnarok.cli.repl import run_repl

    run_repl(console=console)


