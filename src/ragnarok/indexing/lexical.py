"""
Lexical Indexing Subsystem (BM25s).

Builds, persists, and queries inverted BM25 indexes using bm25s[core].
Maintains 1:1 bijective mappings between internal document positions and DuckDB chunk UUIDs.
"""

from __future__ import annotations

import importlib
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import bm25s
import structlog

from ragnarok.core.config import LexicalRetrievalConfig
from ragnarok.core.models import ChildChunk

logger = structlog.get_logger(__name__)


def _load_default_stemmer() -> Any:
    try:
        stemmer_mod = importlib.import_module("Stemmer")
        return stemmer_mod.Stemmer("english")
    except Exception:
        return None


_DEFAULT_STEMMER: Any = _load_default_stemmer()


def tokenize_corpus(
    texts: list[str],
    config: LexicalRetrievalConfig | None = None,
    return_ids: bool = False,
) -> Any:
    """
    Pure procedural tokenization function applying configured BM25s tokenizer settings:
    case normalization, stop words removal, and English stemming.
    """
    cfg = config if config is not None else LexicalRetrievalConfig()
    lower = cfg.case.lower() == "lowercase"
    stopwords: list[str] | str = "en_plus" if cfg.stop_words_removed else []

    tokenize_kwargs: dict[str, Any] = {
        "stopwords": stopwords,
        "lower": lower,
        "show_progress": False,
        "return_ids": return_ids,
    }
    if cfg.stemming_enabled and _DEFAULT_STEMMER is not None:
        tokenize_kwargs["stemmer"] = _DEFAULT_STEMMER

    return bm25s.tokenize(texts, **tokenize_kwargs)


def tokenize_query(
    query: str,
    config: LexicalRetrievalConfig | None = None,
) -> Any:
    """
    Tokenizes a single query using settings identical to the corpus tokenizer.
    """
    return tokenize_corpus([query], config=config)


class LexicalIndex:
    """
    Stateful service managing the BM25s inverted index lifecycle,
    persistence to data/indexes/bm25/, and ordered UUID mappings.
    """

    def __init__(
        self,
        config: LexicalRetrievalConfig | None = None,
        retriever: bm25s.BM25 | None = None,
        chunk_ids: list[UUID] | None = None,
    ) -> None:
        self.config = config if config is not None else LexicalRetrievalConfig()
        self.retriever = retriever
        self.chunk_ids: list[UUID] = chunk_ids if chunk_ids is not None else []

    @property
    def is_empty(self) -> bool:
        """Returns True if the index contains zero documents."""
        return len(self.chunk_ids) == 0 or self.retriever is None

    def build(self, chunks: list[ChildChunk]) -> None:
        """
        Builds a fresh BM25 index from finalized child chunk records.
        Preserves an ordered array of chunk UUIDs matching BM25 internal document positions.
        """
        if not chunks:
            self.retriever = None
            self.chunk_ids = []
            return

        texts = [chunk.content for chunk in chunks]
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]

        tokens = tokenize_corpus(texts, config=self.config)
        retriever = bm25s.BM25(method="lucene")
        retriever.index(tokens, show_progress=False)
        self.retriever = retriever

        logger.info(
            "Built BM25s lexical index",
            chunk_count=len(self.chunk_ids),
        )

    def save(self, index_dir: Path | str) -> None:
        """
        Atomically persists BM25s index artifacts, manifest, and ordered UUID mapping table.
        Purges stale artifacts (while preserving .gitkeep) when the index is empty.
        """
        dir_path = Path(index_dir)
        dir_path.mkdir(parents=True, exist_ok=True)

        if self.retriever is None or len(self.chunk_ids) == 0:
            for item in dir_path.iterdir():
                if item.name == ".gitkeep":
                    continue
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
            manifest = {
                "format_version": 1,
                "backend": "bm25s",
                "chunk_count": 0,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            (dir_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            logger.info("Cleared BM25s lexical index (0 chunks)", directory=str(dir_path))
            return

        with tempfile.TemporaryDirectory(prefix=".bm25_stage_", dir=str(dir_path.parent)) as tmp_str:
            stage_dir = Path(tmp_str)
            self.retriever.save(str(stage_dir))
            (stage_dir / "chunk_ids.json").write_text(
                json.dumps([str(uid) for uid in self.chunk_ids]),
                encoding="utf-8",
            )
            manifest = {
                "format_version": 1,
                "backend": "bm25s",
                "chunk_count": len(self.chunk_ids),
                "case": self.config.case,
                "stop_words_removed": self.config.stop_words_removed,
                "stemming_enabled": self.config.stemming_enabled,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            (stage_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

            for existing in dir_path.iterdir():
                if existing.name == ".gitkeep":
                    continue
                if existing.is_dir():
                    shutil.rmtree(existing, ignore_errors=True)
                else:
                    existing.unlink(missing_ok=True)

            for staged in stage_dir.iterdir():
                shutil.move(str(staged), str(dir_path / staged.name))

        logger.info(
            "Persisted BM25s lexical index",
            directory=str(dir_path),
            chunk_count=len(self.chunk_ids),
        )

    @classmethod
    def load(
        cls,
        index_dir: Path | str,
        config: LexicalRetrievalConfig | None = None,
    ) -> LexicalIndex:
        """
        Loads a persisted BM25s index and its ordered UUID mapping from disk,
        verifying manifest and mapping parity.
        """
        dir_path = Path(index_dir)
        mapping_path = dir_path / "chunk_ids.json"

        if not dir_path.exists() or not mapping_path.exists():
            return cls(config=config)

        try:
            chunk_ids = [UUID(uid) for uid in json.loads(mapping_path.read_text(encoding="utf-8"))]
        except Exception as exc:
            logger.warning("Corrupt BM25s chunk_ids.json; returning empty index", error=str(exc))
            return cls(config=config)

        if not chunk_ids:
            return cls(config=config)

        manifest_path = dir_path / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                expected_count = manifest.get("chunk_count")
                if isinstance(expected_count, int) and expected_count != len(chunk_ids):
                    logger.warning(
                        "BM25s manifest chunk_count mismatch; returning empty index",
                        expected=expected_count,
                        actual=len(chunk_ids),
                    )
                    return cls(config=config)
            except Exception as exc:
                logger.warning("Corrupt BM25s manifest.json", error=str(exc))

        retriever = bm25s.BM25.load(str(dir_path), load_corpus=False)

        logger.info(
            "Loaded BM25s lexical index from disk",
            directory=str(dir_path),
            chunk_count=len(chunk_ids),
        )

        return cls(config=config, retriever=retriever, chunk_ids=chunk_ids)

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[tuple[UUID, float]]:
        """
        Executes BM25 lexical search against the indexed child chunks.
        Returns ordered list of (chunk_id, score) pairs.
        """
        if self.is_empty or self.retriever is None:
            return []

        query_tokens = tokenize_query(query, config=self.config)
        k = min(top_k, len(self.chunk_ids))
        raw_results = self.retriever.retrieve(query_tokens, k=k, show_progress=False)
        if not isinstance(raw_results, tuple):
            return []

        doc_matrix, score_matrix = raw_results
        doc_indices = doc_matrix[0]
        scores = score_matrix[0]

        output: list[tuple[UUID, float]] = []
        for doc_idx, score in zip(doc_indices, scores, strict=True):
            chunk_uuid = self.chunk_ids[int(doc_idx)]
            output.append((chunk_uuid, float(score)))

        return output
