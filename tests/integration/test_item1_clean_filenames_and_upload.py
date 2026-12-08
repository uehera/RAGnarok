"""Tests for clean/deduped filenames, FastEmbed embedder caching, and batch ingestion."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragnarok.api.app import app
from ragnarok.indexing.dense import FastEmbedEmbedder
from ragnarok.storage.database import DatabasePool


def test_clean_filename_and_collision_suffix_and_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "item1_test.duckdb"
    monkeypatch.setenv("DATABASE_URL", str(db_path))
    monkeypatch.setattr(
        "ragnarok.api.routes.resolve_repo_path",
        lambda rel: tmp_path / str(rel),
    )

    with DatabasePool(str(db_path)) as pool:
        pool.init_schema("scripts/init_schema.sql")

    client = TestClient(app)

    # 1. First upload of resume.md -> filename must be exact "resume.md" (no uuid8_ prefix)
    r1 = client.post(
        "/api/ingest",
        files={"file": ("resume.md", b"# Resume v1\n\nPython and DuckDB engineer.\n", "text/markdown")},
    )
    assert r1.status_code == 200
    assert r1.json()["status"] == "success"
    assert r1.json()["filename"] == "resume.md"

    # 2. Second upload of resume.md with DIFFERENT content -> "resume.md(1)"
    r2 = client.post(
        "/api/ingest",
        files={"file": ("resume.md", b"# Resume v2\n\nUpdated RAG systems engineer.\n", "text/markdown")},
    )
    assert r2.status_code == 200
    assert r2.json()["status"] == "success"
    assert r2.json()["filename"] == "resume.md(1)"

    # 3. Third upload with IDENTICAL content -> duplicate
    r3 = client.post(
        "/api/ingest",
        files={"file": ("resume.md", b"# Resume v1\n\nPython and DuckDB engineer.\n", "text/markdown")},
    )
    assert r3.status_code == 200
    assert r3.json()["status"] == "duplicate"

    # 4. Batch upload of 2 distinct files
    rb = client.post(
        "/api/ingest/batch",
        files=[
            ("files", ("notes_a.md", b"# Notes A\n\nHybrid RRF retrieval.\n", "text/markdown")),
            ("files", ("notes_b.md", b"# Notes B\n\nRAES evidence governance.\n", "text/markdown")),
        ],
    )
    assert rb.status_code == 200
    assert rb.json()["processed"] == 2
    assert {item["filename"] for item in rb.json()["results"]} == {"notes_a.md", "notes_b.md"}

    docs = client.get("/api/documents").json()
    filenames = [d["filename"] for d in docs]
    assert "resume.md" in filenames
    assert "resume.md(1)" in filenames
    assert "notes_a.md" in filenames
    assert "notes_b.md" in filenames


def test_fastembed_embedder_reuses_cached_model(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _FakeTextEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
            calls.append(model_name)

    monkeypatch.setattr("fastembed.TextEmbedding", _FakeTextEmbedding)
    monkeypatch.setattr("ragnarok.indexing.dense._EMBEDDER_CACHE", {})

    e1 = FastEmbedEmbedder(model_name="BAAI/bge-small-en-v1.5")
    e2 = FastEmbedEmbedder(model_name="BAAI/bge-small-en-v1.5")
    assert e1._get_model() is e2._get_model()
    assert len(calls) == 1
