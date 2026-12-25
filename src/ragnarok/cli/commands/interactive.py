"""Interactive CLI environments: dev workspace and web UI server."""

from __future__ import annotations

import structlog
import typer
from rich.console import Console

logger = structlog.get_logger(__name__)
console = Console()


def dev_command() -> None:
    """
    Launch interactive Developer Workspace (Dev Deck) for ingestion, diagnostics, and probes.

    Aliases: `rag d`, `rag -dev`, `rag --dev`
    """
    from ragnarok.cli.dev_shell import run_dev_shell

    run_dev_shell(console=console)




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


