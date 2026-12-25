"""
Document Layout Parsing Subsystem.

Extracts reading order, structural tables, and heading hierarchies (#, ##, ###)
using PyMuPDF (pymupdf4llm) for PDFs and direct UTF-8 file reads for Markdown and plain text.
Persists normalized Markdown artifacts to data/parsed/<doc_id>.md, updates relational status,
and captures parser exceptions in processing_jobs.error_message.
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Protocol
from uuid import UUID

import structlog

from ragnarok.core.models import Document
from ragnarok.storage.repository import RelationalRepository

logger = structlog.get_logger(__name__)


class ParserEngineProtocol(Protocol):
    """Protocol contract for interchangeable document layout parsing backends."""

    def parse_to_markdown(self, file_path: Path) -> str:
        """Parses a raw document into normalized Markdown string."""
        ...


_CODE_LANG_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".sql": "sql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".sh": "bash",
}


def _rows_to_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    header = "| " + " | ".join(c.replace("|", "\\|").strip() for c in norm[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = [
        "| " + " | ".join(c.replace("|", "\\|").replace("\n", " ").strip() for c in row) + " |"
        for row in norm[1:]
    ]
    return "\n".join([header, sep, *body])


def _parse_csv_to_markdown(file_path: Path, delimiter: str, max_rows: int = 5000) -> str:
    import csv

    with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        rows = []
        for idx, row in enumerate(reader):
            if idx >= max_rows:
                break
            if any(cell.strip() for cell in row):
                rows.append(row)
    if not rows:
        return ""
    return f"# {file_path.name}\n\n{_rows_to_markdown_table(rows)}"


def _parse_json_to_markdown(file_path: Path) -> str:
    import json

    raw = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return ""
    if file_path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        pretty = json.dumps(records, indent=2, ensure_ascii=False)
    else:
        data = json.loads(raw)
        pretty = json.dumps(data, indent=2, ensure_ascii=False)
    return f"# {file_path.name}\n\n```json\n{pretty}\n```"


def _parse_html_to_markdown(file_path: Path) -> str:
    from html.parser import HTMLParser

    class _HTMLToMarkdown(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self._skip_depth = 0
            self._parts: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if t in ("script", "style", "noscript", "nav", "footer"):
                self._skip_depth += 1
                return
            if self._skip_depth:
                return
            if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self._parts.append(f"\n\n{'#' * int(t[1])} ")
            elif t == "li":
                self._parts.append("\n- ")
            elif t in ("p", "div", "section", "br", "tr"):
                self._parts.append("\n")
            elif t == "pre":
                self._parts.append("\n```\n")

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t in ("script", "style", "noscript", "nav", "footer") and self._skip_depth > 0:
                self._skip_depth -= 1
                return
            if self._skip_depth:
                return
            if t in ("h1", "h2", "h3", "h4", "h5", "h6", "p"):
                self._parts.append("\n")
            elif t == "pre":
                self._parts.append("\n```\n")
            elif t in ("td", "th"):
                self._parts.append(" | ")

        def handle_data(self, data: str) -> None:
            if not self._skip_depth and data.strip():
                self._parts.append(data.strip() + " ")

    parser = _HTMLToMarkdown()
    parser.feed(file_path.read_text(encoding="utf-8", errors="replace"))
    text = "".join(parser._parts).strip()
    return f"# {file_path.name}\n\n{text}" if text else ""


def _parse_docx_to_markdown(file_path: Path, max_uncompressed_bytes: int) -> str:
    import zipfile

    import docx

    with zipfile.ZipFile(file_path, "r") as zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > max_uncompressed_bytes:
            raise ValueError(
                f"DOCX '{file_path.name}' uncompressed size ({total_uncompressed} bytes) exceeds limit."
            )

    doc = docx.Document(str(file_path))
    blocks: list[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading 1"):
            blocks.append(f"# {txt}")
        elif style_name.startswith("heading 2"):
            blocks.append(f"## {txt}")
        elif style_name.startswith("heading 3"):
            blocks.append(f"### {txt}")
        else:
            blocks.append(txt)
    for table in doc.tables:
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        md_tbl = _rows_to_markdown_table(rows)
        if md_tbl:
            blocks.append(md_tbl)
    return "\n\n".join(blocks)


class PyMuPDFParserEngine:
    """
    Lightweight document parsing engine using PyMuPDF (pymupdf4llm) and direct file reads.
    Extracts layout reading order, markdown heading hierarchies, and structural tables from PDFs,
    and directly reads UTF-8 content from Markdown and plain text files.
    """

    def __init__(
        self,
        max_file_bytes: int = 50 * 1024 * 1024,
        max_pdf_pages: int = 500,
    ) -> None:
        self.max_file_bytes = max_file_bytes
        self.max_pdf_pages = max_pdf_pages

    def parse_to_markdown(self, file_path: Path) -> str:
        """Converts file into normalized Markdown."""
        file_size = file_path.stat().st_size
        if file_size > self.max_file_bytes:
            raise ValueError(
                f"File '{file_path.name}' ({file_size} bytes) exceeds parser limit of {self.max_file_bytes} bytes."
            )

        suffix = file_path.suffix.lower()
        # Direct pass-through for Markdown and Plaintext files with zero parser overhead
        if suffix in (".md", ".txt"):
            return file_path.read_text(encoding="utf-8")

        if suffix in (".csv", ".tsv"):
            return _parse_csv_to_markdown(file_path, delimiter="\t" if suffix == ".tsv" else ",")

        if suffix in (".json", ".jsonl"):
            return _parse_json_to_markdown(file_path)

        if suffix in (".html", ".htm"):
            return _parse_html_to_markdown(file_path)

        if suffix in _CODE_LANG_MAP:
            lang = _CODE_LANG_MAP[suffix]
            code_body = file_path.read_text(encoding="utf-8", errors="replace")
            return f"# {file_path.name}\n\n```{lang}\n{code_body}\n```"

        if suffix == ".docx":
            return _parse_docx_to_markdown(file_path, max_uncompressed_bytes=self.max_file_bytes)

        if suffix == ".pdf":
            import fitz
            import pymupdf4llm

            with fitz.open(str(file_path)) as doc:
                if doc.page_count > self.max_pdf_pages:
                    raise ValueError(
                        f"PDF '{file_path.name}' ({doc.page_count} pages) exceeds page limit of {self.max_pdf_pages}."
                    )

            # Fast digital PDF extraction without CPU-heavy OCR
            try:
                raw_md = pymupdf4llm.to_markdown(str(file_path), use_ocr=False)
            except Exception:
                raw_md = pymupdf4llm.to_markdown(str(file_path))

            markdown_text = (
                "\n\n".join(str(page.get("text", "")) for page in raw_md)
                if isinstance(raw_md, list)
                else str(raw_md)
            )

            # Fallback to OCR only if extracted content is empty (scanned image PDF)
            if not markdown_text or len(markdown_text.strip()) < 20:
                try:
                    raw_ocr = pymupdf4llm.to_markdown(str(file_path), use_ocr=True)
                    ocr_text = (
                        "\n\n".join(str(page.get("text", "")) for page in raw_ocr)
                        if isinstance(raw_ocr, list)
                        else str(raw_ocr)
                    )
                    if ocr_text.strip():
                        markdown_text = ocr_text
                except Exception:
                    pass

            return markdown_text

        raise ValueError(f"Unsupported file format for parsing: {suffix}")


# Backward-compatibility alias
DoclingParserEngine = PyMuPDFParserEngine


class DocumentParser:
    """
    Stateful service managing the layout parsing stage (Stage 2).
    Transitions job state, persists Markdown artifacts, and handles failure boundaries.
    """

    def __init__(
        self,
        repository: RelationalRepository,
        parsed_dir: Path | str = "data/parsed",
        engine: ParserEngineProtocol | None = None,
    ) -> None:
        self.repository = repository
        self.parsed_dir = Path(parsed_dir)
        self.parsed_dir.mkdir(parents=True, exist_ok=True)
        self.engine = engine if engine is not None else PyMuPDFParserEngine()

    def parse_document(
        self,
        document_id: UUID,
        job_id: UUID | None = None,
    ) -> tuple[Document, Path]:
        """
        Executes layout parsing for a stored document:
        1. Transitions processing_job to 'parsing' and document to 'parsing'.
        2. Parses document layout using the configured parser engine.
        3. Writes normalized Markdown to data/parsed/<document_id>.md.
        4. Updates document status to 'parsed' and records parsed_file_path.
        5. On error: records full traceback into processing_jobs.error_message,
           transitions job to 'failed', document to 'failed', and re-raises exception.

        Returns:
            tuple[Document, Path]: (updated_document, path_to_parsed_markdown)
        """
        doc = self.repository.get_document(document_id)
        if doc is None:
            raise ValueError(f"Document {document_id} not found in database")

        # Resolve processing job if not explicitly provided
        if job_id is None:
            jobs = self.repository.get_jobs_for_document(document_id)
            if jobs:
                job_id = jobs[-1].job_id

        # 1. Transition to PARSING stage
        self.repository.update_document_status(document_id, status="parsing")
        if job_id is not None:
            self.repository.update_job_stage(job_id, stage="parsing")

        raw_path = Path(doc.raw_file_path)
        if not raw_path.exists():
            if (Path("data/raw") / doc.filename).exists():
                import shutil

                shutil.copy2(Path("data/raw") / doc.filename, raw_path)
            elif Path(doc.filename).exists():
                import shutil

                shutil.copy2(Path(doc.filename), raw_path)

        if doc.parsed_file_path and doc.parsed_file_path.strip():
            parsed_target_path = Path(doc.parsed_file_path)
        else:
            parsed_target_path = self.parsed_dir / f"{document_id}.md"

        try:
            logger.info(
                "Starting document layout parsing",
                document_id=str(document_id),
                raw_path=str(raw_path),
            )

            # 2. Extract layout and normalized markdown directly from raw_path
            markdown_content = self.engine.parse_to_markdown(raw_path)

            if not markdown_content.strip():
                raise ValueError("Parser returned empty content from source document")

            # 3. Persist markdown artifact to disk
            parsed_target_path.write_text(markdown_content, encoding="utf-8")

            # 4. Update document status in database
            self.repository.update_document_status(
                document_id=document_id,
                status="parsed",
                parsed_file_path=str(parsed_target_path),
            )

            updated_doc = self.repository.get_document(document_id)
            assert updated_doc is not None

            logger.info(
                "Document layout parsing completed successfully",
                document_id=str(document_id),
                parsed_path=str(parsed_target_path),
                size_bytes=len(markdown_content.encode("utf-8")),
            )

            return updated_doc, parsed_target_path

        except Exception as exc:
            error_trace = traceback.format_exc()
            logger.error(
                "Document layout parsing failed",
                document_id=str(document_id),
                error=str(exc),
            )

            # 5. Capture error in processing_jobs and update statuses to failed
            self.repository.update_document_status(document_id, status="failed")
            if job_id is not None:
                self.repository.update_job_stage(
                    job_id=job_id,
                    stage="failed",
                    error_message=error_trace,
                )

            raise


def parse_document_to_markdown(file_path: Path, engine: ParserEngineProtocol | None = None) -> str:
    """
    Pure procedural function that converts a document file into normalized Markdown.
    """
    eng = engine if engine is not None else PyMuPDFParserEngine()
    return eng.parse_to_markdown(file_path)
