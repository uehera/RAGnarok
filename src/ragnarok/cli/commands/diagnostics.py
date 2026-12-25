"""System diagnostics CLI commands: stats, raes, and doctor."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import structlog
import typer
from rich.console import Console

logger = structlog.get_logger(__name__)
console = Console()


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


def doctor_command() -> None:
    import ragnarok.cli.main as _main

    """
    Run comprehensive environment, database connectivity, and hardware diagnostics.

    Alias: `rag doc`
    """
    console.rule("[bold cyan]RAGnarok Environment Diagnostic Check[/bold cyan]")

    results = [
        _main.check_python_version(),
        _main.check_critical_imports(),
        _main.check_configuration(),
        _main.check_filesystem_paths(),
        _main.check_database(),
    ]
    _main.check_accelerator()

    console.rule()
    if all(results):
        _main.print_runtime_structure()
        console.print("[bold green]Setup status: READY TO DEVELOP[/bold green]")
        raise typer.Exit(code=0)
    else:
        console.print("[bold red]Setup status: INCOMPLETE — Resolve failures above[/bold red]")
        raise typer.Exit(code=1)


