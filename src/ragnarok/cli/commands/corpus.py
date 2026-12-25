"""Corpus management CLI commands: add, ingest, reindex, and reset."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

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

logger = structlog.get_logger(__name__)
console = Console()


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
