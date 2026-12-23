"""
RAGnarok Developer CLI Admin Deck — Top-Level Commands.

Built with Typer and Rich. Provides concise operational commands with shorthands:
  rag query "<text>"  (q)   — Full retrieval and streaming synthesis
  rag chat            (c)   — Interactive multi-turn developer shell
  rag ingest <path>   (in)  — Document ingestion with progress bars
  rag reindex         (rx)  — Rebuild search indexes (Tantivy + USearch INT8 / legacy) from DuckDB
  rag stats           (st)  — Multi-panel system status dashboard
  rag doctor          (doc) — Environment, database, and hardware diagnostics
  rag test <target>   (t)   — Modular component probes and test suites
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_LOG", "CRITICAL")
try:
    import litellm

    litellm.suppress_debug_info = True
    litellm.set_verbose = False  # pyright: ignore[reportPrivateImportUsage]
except Exception:
    pass

import structlog
import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from ragnarok.cli.probes import test_app
from ragnarok.core.diagnostics import (
    check_accelerator,
    check_configuration,
    check_critical_imports,
    check_database,
    check_filesystem_paths,
    check_python_version,
    print_runtime_structure,
)

logger = structlog.get_logger(__name__)

app = typer.Typer(
    name="rag",
    help="RAGnarok Developer CLI Admin Deck — Unified command interface for retrieval, "
    "ingestion, diagnostics, and component probing.",
    no_args_is_help=False,
    rich_markup_mode="rich",
)
app.add_typer(test_app, name="test", rich_help_panel="Component Probes")
app.add_typer(test_app, name="t", hidden=True)
console = Console()


# ---------------------------------------------------------------------------
# Root Callback: rag -c (chat) and rag -dev (dev workspace)
# ---------------------------------------------------------------------------
@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    chat: bool = typer.Option(
        False,
        "-c",
        "--chat",
        help="Launch interactive Chat Shell for conversational Q&A.",
    ),
    dev: bool = typer.Option(
        False,
        "-dev",
        "--dev",
        help="Launch interactive Developer Workspace for ingestion, diagnostics, and probes.",
    ),
    version: bool = typer.Option(
        False,
        "-V",
        "--version",
        help="Display RAGnarok version and exit.",
    ),
) -> None:
    """RAGnarok CLI Admin Deck & Local Runtime Environments."""
    if version:
        console.print("RAGnarok v1.0.0")
        raise typer.Exit(code=0)
    if ctx.invoked_subcommand is None:
        if chat:
            chat_command()
        elif dev:
            dev_command()
        else:
            console.print(ctx.get_help())
            raise typer.Exit(code=0)


# ---------------------------------------------------------------------------
# rag dev (alias: d, -dev, --dev)
# ---------------------------------------------------------------------------
@app.command(name="dev", rich_help_panel="Interactive Environments")
def dev_command() -> None:
    """
    Launch interactive Developer Workspace (Dev Deck) for ingestion, diagnostics, and probes.

    Aliases: `rag d`, `rag -dev`, `rag --dev`
    """
    from ragnarok.cli.dev_shell import run_dev_shell

    run_dev_shell(console=console)


@app.command(name="d", hidden=True)
def dev_alias() -> None:
    """Shorthand for `rag dev`."""
    dev_command()


# ---------------------------------------------------------------------------
# rag query "<text>" (alias: q)
# ---------------------------------------------------------------------------
@app.command(name="query", rich_help_panel="Pipeline Operations")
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
@app.command(name="q", hidden=True)
def query_alias(
    text: str = typer.Argument(..., help="Query text."),
    strategy: str = typer.Option("hybrid", "--strategy", "-s"),
    no_rerank: bool = typer.Option(False, "--no-rerank"),
    budget: int = typer.Option(0, "--budget", "-b"),
    show_waterfall: bool = typer.Option(False, "--waterfall", "-w"),
    show_provenance: bool = typer.Option(False, "--provenance", "-p"),
    enable_self_rag: bool = typer.Option(False, "--self-rag"),
    enable_rewrite: bool = typer.Option(False, "--rewrite"),
    enable_multi_hop: bool = typer.Option(False, "--multi-hop"),
) -> None:
    """Shorthand for `rag query`."""
    query_command(
        text=text,
        strategy=strategy,
        no_rerank=no_rerank,
        budget=budget,
        show_waterfall=show_waterfall,
        show_provenance=show_provenance,
        enable_self_rag=enable_self_rag,
        enable_rewrite=enable_rewrite,
        enable_multi_hop=enable_multi_hop,
    )


# ---------------------------------------------------------------------------
# rag chat (alias: c)
# ---------------------------------------------------------------------------
@app.command(name="chat", rich_help_panel="Pipeline Operations")
def chat_command() -> None:
    """
    Launch interactive multi-turn developer REPL shell with live streaming.

    Alias: `rag c`
    """
    from ragnarok.cli.repl import run_repl

    run_repl(console=console)


@app.command(name="c", hidden=True)
def chat_alias() -> None:
    """Shorthand for `rag chat`."""
    chat_command()


# ---------------------------------------------------------------------------
# rag add <file_path> [destination] (alias: a)
# ---------------------------------------------------------------------------
@app.command(name="add", rich_help_panel="Pipeline Operations")
def add_command(
    file_path: Path = typer.Argument(
        ...,
        help="Path to external source file to stage into ingestion workspace.",
    ),
    destination: Path = typer.Argument(
        Path("docs"),
        help="Destination directory inside project (defaults to docs/).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Force overwrite existing destination file if different.",
    ),
) -> None:
    """
    Stage an external file into docs/ or custom directory for subsequent ingestion.

    Aliases: `rag add`, `rag a`
    """
    import hashlib
    import shutil

    from rich.table import Table

    resolved_src = file_path.expanduser().resolve()
    if not resolved_src.exists():
        console.print(f"[bold red]Source file not found: {resolved_src}[/bold red]")
        raise typer.Exit(code=1)

    if not resolved_src.is_file():
        console.print(f"[bold red]Source path is not a file: {resolved_src}[/bold red]")
        raise typer.Exit(code=1)

    from ragnarok.core.config import load_config

    config = load_config()
    suffix = resolved_src.suffix.lower()
    if suffix not in config.ingestion.supported_formats:
        console.print(
            f"[bold yellow]Warning: '{suffix}' is not in configured supported formats "
            f"({', '.join(config.ingestion.supported_formats)}).[/bold yellow]"
        )

    # Destination directory setup
    dest_dir = destination.expanduser().resolve()
    if dest_dir.is_file():
        console.print(
            f"[bold red]Destination path is an existing file, must be a directory: {dest_dir}[/bold red]"
        )
        raise typer.Exit(code=1)

    dest_dir.mkdir(parents=True, exist_ok=True)
    target_path = dest_dir / resolved_src.name

    status_str = "Copied"
    if target_path.exists():
        with open(resolved_src, "rb") as f1, open(target_path, "rb") as f2:
            h1 = hashlib.sha256(f1.read()).hexdigest()
            h2 = hashlib.sha256(f2.read()).hexdigest()
        if h1 == h2:
            status_str = "Identical (Skipped)"
        else:
            shutil.copy2(resolved_src, target_path)
            status_str = "Overwritten"
    else:
        shutil.copy2(resolved_src, target_path)

    size_bytes = target_path.stat().st_size
    size_str = (
        f"{size_bytes / 1024:.1f} KB"
        if size_bytes < 1024 * 1024
        else f"{size_bytes / (1024 * 1024):.2f} MB"
    )

    table = Table(
        title="Document Staged to Ingestion Workspace",
        show_header=True,
        header_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("Property", style="bold yellow", width=16)
    table.add_column("Value", style="white")

    table.add_row("Source", str(resolved_src))
    table.add_row("Destination", str(target_path))
    table.add_row("File Size", size_str)
    table.add_row("Status", f"[bold green]{status_str}[/bold green]")
    table.add_row(
        "Next Step",
        f"[bold cyan]uv run rag ingest {destination}[/bold cyan]  (or [cyan]ingest {destination}[/cyan] in [bold yellow]rag -dev[/bold yellow])",
    )
    console.print(table)


@app.command(name="a", hidden=True)
def add_alias(
    file_path: Path = typer.Argument(..., help="Path to source file."),
    destination: Path = typer.Argument(Path("docs"), help="Destination directory."),
    force: bool = typer.Option(False, "--force", "-f", help="Force overwrite."),
) -> None:
    """Shorthand for `rag add`."""
    add_command(file_path, destination, force)


# ---------------------------------------------------------------------------
# rag ingest <path> (alias: in)
# ---------------------------------------------------------------------------
@app.command(name="ingest", rich_help_panel="Pipeline Operations")
def ingest_command(
    path: Path = typer.Argument(..., help="File or directory path to ingest."),
    batch_size: int = typer.Option(
        0, "--batch-size", "-n", help="Override batch size (0=default)."
    ),
) -> None:
    """
    Ingest a single document or directory of documents with deduplication and progress bars.

    Alias: `rag in`
    """
    console.rule("[bold cyan]RAGnarok Document Ingestion[/bold cyan]")

    if not path.exists():
        console.print(f"[bold red]Path not found: {path}[/bold red]")
        raise typer.Exit(code=1)

    try:
        from ragnarok.core.config import load_config

        config = load_config()
        if isinstance(batch_size, int) and batch_size > 0:
            config.ingestion.batch_size = batch_size

        # Collect files to ingest (filtering out internal UUID vault files and metadata artifacts)
        uuid_pattern = re.compile(
            r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\."
        )

        def _is_user_source_file(f: Path) -> bool:
            if f.name.startswith(".") or "Zone.Identifier" in f.name:
                return False
            return not bool(uuid_pattern.match(f.name))

        files: list[Path] = []
        if path.is_file():
            if _is_user_source_file(path):
                files.append(path)
        elif path.is_dir():
            for ext in config.ingestion.supported_formats:
                for candidate in path.rglob(f"*{ext}"):
                    if _is_user_source_file(candidate):
                        files.append(candidate)
        else:
            console.print(f"[bold red]Invalid path: {path}[/bold red]")
            raise typer.Exit(code=1)

        if not files:
            console.print(f"[yellow]No supported user files found in: {path}[/yellow]")
            console.print(
                f"[dim]Supported formats: {', '.join(config.ingestion.supported_formats)}[/dim]"
            )
            raise typer.Exit(code=0)

        console.print(f"[dim]Found {len(files)} files to ingest[/dim]")

        # Process with progress bar
        succeeded = 0
        quarantined = 0
        failed = 0
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(complete_style="green", finished_style="green"),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Ingesting documents...", total=len(files))

            from ragnarok.core.models import Document
            from ragnarok.ingestion.pipeline import IngestionPipeline
            from ragnarok.storage.database import get_db_pool
            from ragnarok.storage.repository import RelationalRepository

            db_url = os.getenv("DATABASE_URL", config.secrets.database_url)
            pool = get_db_pool(db_url)
            repo = RelationalRepository(pool)
            pipeline = IngestionPipeline(repository=repo, config=config)

            newly_chunked_docs: list[Document] = []
            indexed_count = 0
            for file_path in files:
                try:
                    progress.update(task, description=f"Processing: {file_path.name}")

                    doc, is_duplicate = pipeline.process_file(file_path)

                    if is_duplicate:
                        console.print(
                            f"  [dim yellow][SKIPPED DUPLICATE][/dim yellow] {file_path.name}"
                        )
                        succeeded += 1
                    elif doc is not None and doc.status == "failed":
                        quarantined += 1
                        console.print(
                            f"  [bold red][FAILED / QUARANTINED][/bold red] {file_path.name} (IPI threat intercepted, isolated to data/quarantine/)"
                        )
                    else:
                        succeeded += 1
                        if doc is not None:
                            newly_chunked_docs.append(doc)
                        console.print(f"  [bold green][PARSED][/bold green] {file_path.name}")

                except Exception as e:
                    failed += 1
                    console.print(f"  [bold red][FAILED][/bold red] {file_path.name} — {e}")
                finally:
                    progress.advance(task)

            # Stage 5: Build or incrementally update search indexes
            from ragnarok.core.config import resolve_repo_path

            use_tantivy_usearch = (
                config.indexing.backend == "tantivy_usearch" and not config.raes.enabled
            )
            if use_tantivy_usearch:
                lexical_dir = resolve_repo_path(config.indexing.tantivy_dir)
                lexical_ready = (lexical_dir / "meta.json").exists()
                dense_file = resolve_repo_path(config.indexing.usearch_path)
                dense_ready = dense_file.exists()
                idx_label = "Tantivy & USearch INT8"
            else:
                lexical_dir = resolve_repo_path("data/indexes/bm25")
                lexical_ready = lexical_dir.exists() and any(
                    f.name != ".gitkeep" for f in lexical_dir.iterdir()
                )
                dense_dir = resolve_repo_path("data/indexes/dense")
                dense_ready = dense_dir.exists() and (dense_dir / "index.tvim").exists()
                idx_label = "BM25s & TurboVec"

            if newly_chunked_docs or not lexical_ready:
                try:
                    progress.update(
                        task, description=f"Updating {idx_label} search indexes..."
                    )
                    if dense_ready and newly_chunked_docs:
                        for d in newly_chunked_docs:
                            indexed_count = pipeline.reindex_document(d.document_id)
                    else:
                        indexed_count = pipeline.reindex()
                    console.print(
                        f"[dim]Indexed {indexed_count} child chunks into {idx_label}[/dim]"
                    )
                except Exception as e:
                    console.print(f"  [yellow]Indexing warning: {e}[/yellow]")

        # Summary
        console.print()
        if failed == 0 and quarantined == 0:
            console.rule("[bold green]Ingestion Status: Clean Execution (All Parsed)[/bold green]")
            console.print(
                f"[bold green]✓ Ingestion complete (All parsed):[/bold green] [bold green]{succeeded} parsed[/bold green], 0 failed out of {len(files)} files"
            )
        else:
            console.rule("[bold red]Ingestion Status: Failures & Threats Detected[/bold red]")
            console.print(
                f"[bold red]✗ Ingestion complete (Failures detected):[/bold red] [bold green]{succeeded} parsed[/bold green], "
                f"[bold red]{quarantined} quarantined[/bold red], [bold red]{failed} failed[/bold red] out of {len(files)} files"
            )

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Ingestion failed: {e}[/bold red]")
        logger.error("Ingestion command failed", error=str(e))
        raise typer.Exit(code=1) from e


@app.command(name="in", hidden=True)
def ingest_alias(
    path: Path = typer.Argument(..., help="File or directory path."),
    batch_size: int = typer.Option(0, "--batch-size", "-n"),
) -> None:
    """Shorthand for `rag ingest`."""
    ingest_command(path, batch_size)


# ---------------------------------------------------------------------------
# rag reindex (alias: rx)
# ---------------------------------------------------------------------------
@app.command(name="reindex", rich_help_panel="Pipeline Operations")
def reindex_command() -> None:
    """
    Rebuild lexical and dense search indexes (Tantivy + USearch INT8 or legacy) from DuckDB chunks.

    Alias: `rag rx`
    """
    console.rule("[bold cyan]RAGnarok Index Rebuild[/bold cyan]")
    console.print("[dim]Rebuilding search indexes from DuckDB child chunks...[/dim]")

    try:
        from ragnarok.core.config import load_config
        from ragnarok.indexing.reindexer import ReindexService
        from ragnarok.storage.database import DatabasePool
        from ragnarok.storage.repository import RelationalRepository

        config = load_config()
        db_url = os.getenv("DATABASE_URL", config.secrets.database_url)
        pool = DatabasePool(db_url)
        repo = RelationalRepository(pool)
        reindexer = ReindexService(repository=repo, config=config)

        start = time.perf_counter()
        count = reindexer.reindex_all()
        elapsed = (time.perf_counter() - start) * 1000.0

        console.print(
            f"\n[bold green]✓ Indexes rebuilt successfully ({count} chunks)[/bold green] in {elapsed:.0f} ms"
        )

    except Exception as e:
        console.print(f"[bold red]Reindex failed: {e}[/bold red]")
        logger.error("Reindex command failed", error=str(e))
        raise typer.Exit(code=1) from e


@app.command(name="rx", hidden=True)
def reindex_alias() -> None:
    """Shorthand for `rag reindex`."""
    reindex_command()


# ---------------------------------------------------------------------------
# rag reset
# ---------------------------------------------------------------------------
@app.command(name="reset", rich_help_panel="Pipeline Operations")
def reset_command(
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
) -> None:
    """Clear all indexed documents, chunks, search indexes, and quarantine files."""
    from ragnarok.core.config import load_config, resolve_repo_path
    from ragnarok.storage.database import clear_library_corpus

    if not yes and not typer.confirm("Clear all indexed documents, indexes, and quarantine files?"):
        console.print("[dim]Cancelled.[/dim]")
        return

    config = load_config()
    result = clear_library_corpus(
        db_path=resolve_repo_path(config.secrets.db_path),
        bm25_path=resolve_repo_path("data/indexes/bm25"),
        dense_path=resolve_repo_path("data/indexes/dense"),
        quarantine_path=resolve_repo_path(config.guardrails.quarantine_directory),
        extra_dirs=(
            resolve_repo_path("data/parsed"),
            resolve_repo_path("data/raw"),
            resolve_repo_path("data/staging"),
            resolve_repo_path("data/uploads"),
        ),
    )
    console.print(
        f"[bold green]✓ Library cleared[/bold green]: "
        f"{result['deleted_documents']} documents, {result['deleted_chunks']} chunks, "
        f"{result['cleared_artifacts']} artifacts removed."
    )


# ---------------------------------------------------------------------------
# rag stats (alias: st)
# ---------------------------------------------------------------------------
@app.command(name="stats", rich_help_panel="Diagnostics")
def stats_command() -> None:
    """
    Display a Rich dashboard of database records, index sizes, and storage metrics.

    Alias: `rag st`
    """
    console.rule("[bold cyan]RAGnarok System Status[/bold cyan]")

    try:
        from ragnarok.cli.visuals import render_stats_dashboard
        from ragnarok.core.config import load_config, resolve_repo_path
        from ragnarok.storage.database import inspect_corpus_and_index_health

        config = load_config()
        bm25_path = resolve_repo_path("data/indexes/bm25")
        dense_path = resolve_repo_path("data/indexes/dense")
        health = inspect_corpus_and_index_health(
            db_path=resolve_repo_path(config.secrets.db_path),
            bm25_path=bm25_path,
            dense_path=dense_path,
            quarantine_path=resolve_repo_path(config.guardrails.quarantine_directory),
        )
        if health["db_status"] != "online":
            console.print(
                f"[yellow]Database status ({health['db_status']}): {health['db_error']}[/yellow]"
            )

        db_stats: dict[str, int | str | None] = {
            "documents": health["document_count"],
            "parent_chunks": health["parent_chunk_count"],
            "chunks": health["child_chunk_count"],
            "jobs_completed": health["jobs_completed"],
            "jobs_failed": health["jobs_failed"],
            "db_status": health["db_status"],
        }

        def dir_size_mb(dir_path: Path) -> float:
            total = 0
            if dir_path.exists():
                for f in dir_path.rglob("*"):
                    if f.is_file():
                        total += f.stat().st_size
            return total / (1024 * 1024)

        child_cnt = health["child_chunk_count"]
        use_tantivy_usearch = (
            config.indexing.backend == "tantivy_usearch" and not config.raes.enabled
        )
        tantivy_path = resolve_repo_path(config.indexing.tantivy_dir)
        usearch_dir = resolve_repo_path(config.indexing.usearch_path).parent
        if use_tantivy_usearch:
            lexical_size_mb = dir_size_mb(tantivy_path)
            dense_size_mb = dir_size_mb(usearch_dir)
            lexical_label = "Tantivy Lexical Index"
            lexical_path_label = config.indexing.tantivy_dir.rstrip("/") + "/"
            dense_label = f"USearch {config.indexing.usearch_dtype.upper()} Dense Index"
            dense_path_label = str(Path(config.indexing.usearch_path).parent).rstrip("/") + "/"
        else:
            lexical_size_mb = dir_size_mb(bm25_path)
            dense_size_mb = dir_size_mb(dense_path)
            lexical_label = "BM25s Lexical Index"
            lexical_path_label = "data/indexes/bm25/"
            dense_label = "TurboVec Dense Index"
            dense_path_label = "data/indexes/dense/"

        index_stats: dict[str, Any] = {
            "bm25_terms": child_cnt if child_cnt is not None else "N/A",
            "bm25_size_mb": lexical_size_mb,
            "bm25_ready": health["bm25_index_ready"],
            "lexical_label": lexical_label,
            "lexical_path": lexical_path_label,
            "dense_vectors": child_cnt if child_cnt is not None else "N/A",
            "dense_dim": config.dense_retrieval.vector_dimension,
            "dense_size_mb": dense_size_mb,
            "dense_ready": health["dense_index_ready"],
            "dense_label": dense_label,
            "dense_path": dense_path_label,
            "db_size_mb": (
                health["db_size_bytes"] / (1024 * 1024)
                if health["db_size_bytes"] is not None
                else 0.0
            ),
            "quarantined_files": health["quarantine_count"],
        }

        render_stats_dashboard(
            db_stats=db_stats,
            index_stats=index_stats,
            console=console,
        )

    except Exception as e:
        console.print(f"[bold red]Stats command failed: {e}[/bold red]")
        logger.error("Stats command failed", error=str(e))
        raise typer.Exit(code=1) from e


@app.command(name="st", hidden=True)
def stats_alias() -> None:
    """Shorthand for `rag stats`."""
    stats_command()


@app.command(name="raes", rich_help_panel="Diagnostics")
def raes_command() -> None:
    """
    Inspect RAES Evidence Governance configuration, safeguard gates, and EvidenceRegistry status.
    """
    from rich.panel import Panel
    from rich.table import Table

    from ragnarok.core.config import load_config
    from ragnarok.storage.database import get_db_pool

    console.rule("[bold cyan]RAES Evidence Governance & Safeguard Gates[/bold cyan]")
    cfg = load_config()
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", width=26)
    grid.add_column(style="white")

    grid.add_row("RAES Pipeline", f"enabled={cfg.raes.enabled} · mode={cfg.raes.security_mode.value}")
    grid.add_row("Fail-Closed Policy", f"allow_fallback_on_error={cfg.raes.allow_fallback_on_error}")
    grid.add_row(
        "Classifier Gates",
        f"j10.enabled={cfg.raes.models.j10.enabled} · c09.enabled={cfg.raes.models.c09.enabled}",
    )
    grid.add_row(
        "Output Grounding Guard",
        f"enable_grounding_check={cfg.guardrails.enable_grounding_check} · backend={cfg.guardrails.classifier_backend}",
    )
    grid.add_row(
        "Multi-Hop Bridge",
        f"enable_multi_hop={cfg.hybrid_retrieval.enable_multi_hop} (opt-in via --multi-hop / /multihop)",
    )

    try:
        db_url = os.getenv("DATABASE_URL", cfg.secrets.db_path)
        pool = get_db_pool(db_url)
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM evidence_records;")
            ev_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM eligibility_decisions;")
            dec_count = cur.fetchone()[0]
        grid.add_row(
            "EvidenceRegistry (DuckDB)",
            f"evidence_records={ev_count} · eligibility_decisions={dec_count}",
        )
    except Exception as exc:
        err_msg = str(exc).splitlines()[0]
        if "Conflicting lock" in str(exc):
            grid.add_row(
                "EvidenceRegistry (DuckDB)",
                "[yellow]Locked by another RAGnarok process (e.g., 'rag ui')[/yellow]",
            )
        elif "does not exist" in str(exc):
            grid.add_row(
                "EvidenceRegistry (DuckDB)",
                "[yellow]Uninitialized (run 'rag ingest <path>' to initialize DuckDB)[/yellow]",
            )
        else:
            grid.add_row(
                "EvidenceRegistry (DuckDB)",
                f"[yellow]Unavailable ({err_msg})[/yellow]",
            )

    console.print(
        Panel(
            grid,
            title="[bold cyan]RAES Governance Summary[/bold cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
    )


# ---------------------------------------------------------------------------
# rag doctor (alias: doc)
# ---------------------------------------------------------------------------
@app.command(name="doctor", rich_help_panel="Diagnostics")
def doctor_command() -> None:
    """
    Run comprehensive environment, database connectivity, and hardware diagnostics.

    Alias: `rag doc`
    """
    console.rule("[bold cyan]RAGnarok Environment Diagnostic Check[/bold cyan]")

    results = [
        check_python_version(),
        check_critical_imports(),
        check_configuration(),
        check_filesystem_paths(),
        check_database(),
    ]
    check_accelerator()

    console.rule()
    if all(results):
        print_runtime_structure()
        console.print("[bold green]Setup status: READY TO DEVELOP[/bold green]")
        raise typer.Exit(code=0)
    else:
        console.print("[bold red]Setup status: INCOMPLETE — Resolve failures above[/bold red]")
        raise typer.Exit(code=1)


@app.command(name="doc", hidden=True)
def doctor_alias() -> None:
    """Shorthand for `rag doctor`."""
    doctor_command()


# ---------------------------------------------------------------------------
# rag ui (alias: serve)
# ---------------------------------------------------------------------------
@app.command(name="ui", rich_help_panel="Interactive Environments")
def ui_command(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Bind host address."),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
) -> None:
    """
    Launch the interactive RAGnarok Web Interface & FastAPI Server.

    Alias: `rag serve`
    """
    import uvicorn

    console.rule("[bold cyan]RAGnarok Web Interface & API Server[/bold cyan]")
    console.print(f"🔱 Server starting at: [bold green]http://{host}:{port}[/bold green]")
    console.print(f"📖 Swagger OpenAPI docs: [bold cyan]http://{host}:{port}/docs[/bold cyan]")
    console.print("[dim]Press Ctrl+C to stop the web server[/dim]\n")

    try:
        uvicorn.run("ragnarok.api.app:app", host=host, port=port, reload=reload)
    except Exception as e:
        logger.error("Web server terminated with error", error=str(e))
        raise typer.Exit(code=1) from e


@app.command(name="serve", hidden=True)
def serve_alias(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Bind host address."),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
) -> None:
    """Shorthand alias for `rag ui`."""
    ui_command(host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
