"""Unit tests for Tier-1 (.csv, .json, .html, code) and .docx local-first parsers."""

from __future__ import annotations

from pathlib import Path

import docx
import pytest

from ragnarok.ingestion.parser import PyMuPDFParserEngine


def test_parse_csv_and_tsv(tmp_path: Path) -> None:
    engine = PyMuPDFParserEngine()
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("service,port,status\napi,8000,ok\n", encoding="utf-8")
    md_csv = engine.parse_to_markdown(csv_file)
    assert "| service | port | status |" in md_csv
    assert "| api | 8000 | ok |" in md_csv

    tsv_file = tmp_path / "metrics.tsv"
    tsv_file.write_text("service\tport\nworker\t9000\n", encoding="utf-8")
    md_tsv = engine.parse_to_markdown(tsv_file)
    assert "| worker | 9000 |" in md_tsv


def test_parse_json_and_jsonl(tmp_path: Path) -> None:
    engine = PyMuPDFParserEngine()
    j_file = tmp_path / "config.json"
    j_file.write_text('{"gateway": "quantum-mesh", "port": 8443}', encoding="utf-8")
    md_j = engine.parse_to_markdown(j_file)
    assert "```json" in md_j
    assert '"port": 8443' in md_j

    jl_file = tmp_path / "events.jsonl"
    jl_file.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")
    md_jl = engine.parse_to_markdown(jl_file)
    assert '"id": 2' in md_jl


def test_parse_html_strips_scripts_and_keeps_headings(tmp_path: Path) -> None:
    engine = PyMuPDFParserEngine()
    html_file = tmp_path / "doc.html"
    html_file.write_text(
        "<html><head><script>alert(1)</script><style>body{}</style></head>"
        "<body><h1>Service Guide</h1><p>Listen on port 8443.</p></body></html>",
        encoding="utf-8",
    )
    md = engine.parse_to_markdown(html_file)
    assert "# Service Guide" in md
    assert "Listen on port 8443." in md
    assert "alert(1)" not in md


def test_parse_code_file(tmp_path: Path) -> None:
    engine = PyMuPDFParserEngine()
    py_file = tmp_path / "hello.py"
    py_file.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    md = engine.parse_to_markdown(py_file)
    assert "```python" in md
    assert "def greet():" in md


def test_parse_docx_headings_and_tables(tmp_path: Path) -> None:
    doc_path = tmp_path / "spec.docx"
    d = docx.Document()
    d.add_heading("Project Nebula", level=1)
    d.add_paragraph("Uses Quantum-Mesh on port 8443.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Key"
    tbl.cell(0, 1).text = "Value"
    tbl.cell(1, 0).text = "SLA"
    tbl.cell(1, 1).text = "15 min"
    d.save(str(doc_path))

    engine = PyMuPDFParserEngine()
    md = engine.parse_to_markdown(doc_path)
    assert "# Project Nebula" in md
    assert "Uses Quantum-Mesh on port 8443." in md
    assert "| SLA | 15 min |" in md

    # Uncompressed ZIP bomb limit check
    tiny_engine = PyMuPDFParserEngine(max_file_bytes=10)
    with pytest.raises(ValueError, match="exceeds parser limit"):
        tiny_engine.parse_to_markdown(doc_path)
