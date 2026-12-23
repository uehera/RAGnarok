"""
Tantivy Incremental Lexical Indexing Subsystem.

Provides disk-backed, incremental BM25 full-text indexing and single-document deletion
using Tantivy (Rust), implementing the same search contract as LexicalIndex.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import UUID

import structlog
import tantivy

from ragnarok.core.models import ChildChunk

logger = structlog.get_logger(__name__)


def _build_tantivy_schema() -> tantivy.Schema:
    builder = tantivy.SchemaBuilder()
    builder.add_text_field("chunk_id", stored=True, tokenizer_name="raw")
    builder.add_text_field("document_id", stored=True, tokenizer_name="raw")
    builder.add_text_field("parent_chunk_id", stored=True, tokenizer_name="raw")
    builder.add_text_field("heading_path", stored=False, tokenizer_name="en_stem")
    builder.add_text_field("content", stored=False, tokenizer_name="en_stem")
    return builder.build()


class TantivyLexicalIndex:
    """Disk-backed incremental BM25 index powered by Tantivy."""

    def __init__(self, index_dir: Path | str = "data/indexes/tantivy") -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.schema = _build_tantivy_schema()
        meta_file = self.index_dir / "meta.json"
        if meta_file.exists():
            self.index = tantivy.Index.open(str(self.index_dir))
        else:
            self.index = tantivy.Index(self.schema, path=str(self.index_dir))

    @property
    def is_empty(self) -> bool:
        self.index.reload()
        return self.index.searcher().num_docs == 0

    def build(self, chunks: list[ChildChunk]) -> None:
        """Rebuild the Tantivy index cleanly from the supplied child chunks."""
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir, ignore_errors=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index = tantivy.Index(self.schema, path=str(self.index_dir))
        if chunks:
            self.add_chunks(chunks)
        else:
            writer = self.index.writer()
            writer.commit()
            self.index.reload()

    def add_chunks(self, chunks: list[ChildChunk]) -> int:
        """Incrementally index child chunks into Tantivy."""
        if not chunks:
            return 0
        writer = self.index.writer()
        for c in chunks:
            writer.add_document(
                tantivy.Document(
                    chunk_id=str(c.chunk_id),
                    document_id=str(c.document_id),
                    parent_chunk_id=str(c.parent_chunk_id),
                    heading_path=" ".join(c.heading_path or []),
                    content=c.content,
                )
            )
        writer.commit()
        self.index.reload()
        return len(chunks)

    def delete_document(self, document_id: UUID) -> None:
        """Incrementally delete all indexed chunks belonging to document_id."""
        writer = self.index.writer()
        writer.delete_documents_by_term("document_id", str(document_id))
        writer.commit()
        self.index.reload()

    def search(self, query: str, top_k: int = 10) -> list[tuple[UUID, float]]:
        """Execute BM25 search returning ordered (chunk_id, score) pairs."""
        if not query or not query.strip():
            return []
        self.index.reload()
        searcher = self.index.searcher()
        if searcher.num_docs == 0:
            return []

        try:
            parsed = self.index.parse_query(query, ["content", "heading_path"])
        except Exception:
            safe_q = " ".join(ch if ch.isalnum() else " " for ch in query).strip()
            if not safe_q:
                return []
            parsed = self.index.parse_query(safe_q, ["content", "heading_path"])

        res = searcher.search(parsed, min(top_k, searcher.num_docs))
        output: list[tuple[UUID, float]] = []
        for score, addr in res.hits:
            doc = searcher.doc(addr)
            cid_vals = doc["chunk_id"]
            if cid_vals:
                output.append((UUID(str(cid_vals[0])), float(score)))
        return output

    @classmethod
    def load(cls, dir_path: Path | str) -> TantivyLexicalIndex:
        return cls(index_dir=dir_path)
