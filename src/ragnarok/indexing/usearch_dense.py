"""
USearch INT8 Incremental Dense Vector Indexing Subsystem.

Provides memory-mapped, CPU-optimized HNSW vector search with INT8 scalar quantization
and true incremental single-document add/remove using DuckDB uint64 vector keys.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal
from uuid import UUID

import numpy as np
import structlog
from usearch.index import Index as USearchRawIndex

from ragnarok.core.config import DenseRetrievalConfig
from ragnarok.core.models import ChildChunk
from ragnarok.indexing.dense import EmbedderProtocol, FastEmbedEmbedder, l2_normalize
from ragnarok.storage.repository import compute_vector_key

logger = structlog.get_logger(__name__)


class USearchDenseIndex:
    """Incremental INT8 HNSW dense vector index backed by USearch + key map."""

    def __init__(
        self,
        config: DenseRetrievalConfig | None = None,
        index_path: Path | str = "data/indexes/usearch/vectors.usearch",
        dtype: Literal["i8", "f16", "f32"] = "i8",
        embedder: EmbedderProtocol | None = None,
        load_existing: bool = True,
    ) -> None:
        self.config = config if config is not None else DenseRetrievalConfig()
        self.index_path = Path(index_path)
        self.keymap_path = self.index_path.with_suffix(".keymap.json")
        self.dtype = dtype
        self.embedder = (
            embedder
            if embedder is not None
            else FastEmbedEmbedder(model_name=self.config.model)
        )
        self._key_to_uuid: dict[int, UUID] = {}
        self._uuid_to_key: dict[UUID, int] = {}
        self.index = self._load_or_init() if load_existing else self._new_raw_index()

    def _new_raw_index(self) -> USearchRawIndex:
        return USearchRawIndex(
            ndim=self.config.vector_dimension,
            metric="cos",
            dtype=self.dtype,
            connectivity=16,
            expansion_add=128,
            expansion_search=64,
        )

    def _load_or_init(self) -> USearchRawIndex:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        idx = self._new_raw_index()
        if self.index_path.exists() and self.keymap_path.exists():
            idx.load(str(self.index_path))
            raw_map = json.loads(self.keymap_path.read_text(encoding="utf-8"))
            self._key_to_uuid = {int(k): UUID(v) for k, v in raw_map.items()}
            self._uuid_to_key = {v: int(k) for k, v in raw_map.items()}
        return idx

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index.save(str(self.index_path))
        self.keymap_path.write_text(
            json.dumps({str(k): str(v) for k, v in self._key_to_uuid.items()}),
            encoding="utf-8",
        )

    @property
    def is_empty(self) -> bool:
        return len(self.index) == 0

    def build(self, chunks: list[ChildChunk]) -> None:
        """Rebuild the USearch INT8 index cleanly from child chunks."""
        self.index = self._new_raw_index()
        self._key_to_uuid.clear()
        self._uuid_to_key.clear()
        if chunks:
            self.add_chunks(chunks)
        else:
            self.save()

    def add_chunks(self, chunks: list[ChildChunk]) -> int:
        """Incrementally embed and insert child chunks into USearch."""
        if not chunks:
            return 0
        texts = [c.content for c in chunks]
        vecs = self.embedder.embed_texts(texts)
        if vecs.shape[1] != self.config.vector_dimension:
            raise ValueError(
                f"Embedding dim {vecs.shape[1]} != configured {self.config.vector_dimension}"
            )
        vecs = np.ascontiguousarray(l2_normalize(vecs), dtype=np.float32)
        keys = np.array([compute_vector_key(c.chunk_id) for c in chunks], dtype=np.uint64)

        # Remove any existing keys first so re-adding is idempotent
        existing = [int(k) for k in keys if int(k) in self._key_to_uuid]
        if existing:
            self.index.remove(np.array(existing, dtype=np.uint64))

        self.index.add(keys, vecs)
        for k, c in zip(keys.tolist(), chunks, strict=True):
            self._key_to_uuid[int(k)] = c.chunk_id
            self._uuid_to_key[c.chunk_id] = int(k)
        self.save()
        return len(chunks)

    def delete_keys(self, vector_keys: list[int]) -> int:
        """Incrementally remove deleted document vector keys from USearch."""
        if not vector_keys:
            return 0
        present = [int(k) for k in vector_keys if int(k) in self._key_to_uuid]
        if not present:
            return 0
        self.index.remove(np.array(present, dtype=np.uint64))
        for k in present:
            uid = self._key_to_uuid.pop(k, None)
            if uid is not None:
                self._uuid_to_key.pop(uid, None)
        self.save()
        return len(present)

    def search(
        self,
        query: str,
        top_k: int = 10,
        allowlist: list[UUID] | None = None,
    ) -> list[tuple[UUID, float]]:
        """Execute cosine similarity search and return (chunk_id, similarity_score) pairs."""
        if self.is_empty:
            return []

        qvec = self.embedder.embed_texts([query])
        qvec = np.ascontiguousarray(l2_normalize(qvec), dtype=np.float32)[0]
        allowed_set = set(allowlist) if allowlist is not None else None
        if allowed_set is not None and len(allowed_set) == 0:
            return []

        fetch_k = min(len(self.index), top_k * 3 if allowed_set is not None else top_k)
        matches = self.index.search(qvec, max(1, fetch_k))
        results: list[tuple[UUID, float]] = []
        for key, dist in zip(matches.keys.tolist(), matches.distances.tolist(), strict=True):
            uid = self._key_to_uuid.get(int(key))
            if uid is None:
                continue
            if allowed_set is not None and uid not in allowed_set:
                continue
            similarity = max(0.0, 1.0 - float(dist))
            results.append((uid, similarity))
            if len(results) >= top_k:
                break
        return results

    @classmethod
    def load(
        cls,
        index_path: Path | str,
        config: DenseRetrievalConfig | None = None,
        dtype: Literal["i8", "f16", "f32"] = "i8",
        embedder: EmbedderProtocol | None = None,
    ) -> USearchDenseIndex:
        return cls(config=config, index_path=index_path, dtype=dtype, embedder=embedder)
