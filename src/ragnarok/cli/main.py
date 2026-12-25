"""
RAGnarok Developer CLI Admin Deck — Top-Level Entrypoint.

Composes modular commands from `ragnarok.cli.commands`:
- `interactive`: `dev` (`d`), `ui` (`serve`)
- `query_chat`: `query` (`q`), `chat` (`c`)
- `corpus`: `add` (`a`), `ingest` (`in`), `reindex` (`rx`), `reset`
- `diagnostics`: `stats` (`st`), `raes`, `doctor` (`doc`)
"""

from __future__ import annotations

import os
from pathlib import Path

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

from ragnarok.cli.commands.corpus import (
    add_command,
    ingest_command,
    reindex_command,
    reset_command,
)
from ragnarok.cli.commands.diagnostics import (
    doctor_command,
    raes_command,
    stats_command,
)
from ragnarok.cli.commands.interactive import dev_command, ui_command
from ragnarok.cli.commands.query_chat import chat_command, query_command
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
# Primary Commands
# ---------------------------------------------------------------------------
app.command(name="dev", rich_help_panel="Interactive Environments")(dev_command)
app.command(name="ui", rich_help_panel="Interactive Environments")(ui_command)
app.command(name="query", rich_help_panel="Pipeline Operations")(query_command)
app.command(name="chat", rich_help_panel="Pipeline Operations")(chat_command)
app.command(name="add", rich_help_panel="Pipeline Operations")(add_command)
app.command(name="ingest", rich_help_panel="Pipeline Operations")(ingest_command)
app.command(name="reindex", rich_help_panel="Pipeline Operations")(reindex_command)
app.command(name="reset", rich_help_panel="Pipeline Operations")(reset_command)
app.command(name="stats", rich_help_panel="Diagnostics")(stats_command)
app.command(name="raes", rich_help_panel="Diagnostics")(raes_command)
app.command(name="doctor", rich_help_panel="Diagnostics")(doctor_command)


# ---------------------------------------------------------------------------
# Hidden Shorthand Aliases
# ---------------------------------------------------------------------------
@app.command(name="d", hidden=True)
def dev_alias() -> None:
    """Shorthand alias for `rag dev`."""
    dev_command()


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


@app.command(name="c", hidden=True)
def chat_alias() -> None:
    """Shorthand for `rag chat`."""
    chat_command()


@app.command(name="a", hidden=True)
def add_alias(
    file_path: Path = typer.Argument(..., help="Path to source file."),
    destination: Path = typer.Argument(Path("docs"), help="Destination directory."),
    force: bool = typer.Option(False, "--force", "-f", help="Force overwrite."),
) -> None:
    """Shorthand for `rag add`."""
    add_command(file_path, destination, force)


@app.command(name="in", hidden=True)
def ingest_alias(
    path: Path = typer.Argument(..., help="File or directory path."),
    batch_size: int = typer.Option(0, "--batch-size", "-n"),
) -> None:
    """Shorthand for `rag ingest`."""
    ingest_command(path, batch_size)


@app.command(name="rx", hidden=True)
def reindex_alias() -> None:
    """Shorthand for `rag reindex`."""
    reindex_command()


@app.command(name="st", hidden=True)
def stats_alias() -> None:
    """Shorthand for `rag stats`."""
    stats_command()


@app.command(name="doc", hidden=True)
def doctor_alias() -> None:
    """Shorthand for `rag doctor`."""
    doctor_command()


@app.command(name="serve", hidden=True)
def serve_alias(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Bind host address."),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
) -> None:
    """Shorthand alias for `rag ui`."""
    ui_command(host=host, port=port, reload=reload)


__all__ = [
    "add_alias",
    "add_command",
    "app",
    "chat_alias",
    "chat_command",
    "check_accelerator",
    "check_configuration",
    "check_critical_imports",
    "check_database",
    "check_filesystem_paths",
    "check_python_version",
    "console",
    "dev_alias",
    "dev_command",
    "doctor_alias",
    "doctor_command",
    "ingest_alias",
    "ingest_command",
    "main_callback",
    "print_runtime_structure",
    "query_alias",
    "query_command",
    "raes_command",
    "reindex_alias",
    "reindex_command",
    "reset_command",
    "serve_alias",
    "stats_alias",
    "stats_command",
    "ui_command",
]

if __name__ == "__main__":
    app()
