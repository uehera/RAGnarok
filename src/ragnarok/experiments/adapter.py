"""
Real-Dataset Execution Adapter & Alignment Validator for RAGnarok (Mission B3.2).

Loads canonical local benchmarks (SciFact, NFCorpus, RGB, MultiHop-RAG) without
modifying frozen source files or fabricating security/provenance metadata,
validates query-to-document alignment, and supports deterministic query slicing.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import duckdb
from pydantic import BaseModel, Field

from ragnarok.experiments.datasets import CANONICAL_DATASET_SPECS, verify_dataset_integrity
from ragnarok.experiments.determinism import canonical_json_dumps
from ragnarok.experiments.seeding import SeedManager

SupportedDatasetName = Literal["scifact", "nfcorpus", "rgb", "multihop_rag"]


class BenchmarkDocument(BaseModel):
    """Canonical representation of a benchmark document without fabricated provenance."""

    doc_id: str
    text: str
    title: str | None = None
    source_ref: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkQuery(BaseModel):
    """Canonical representation of a benchmark query and its explicit relevance labels."""

    query_id: str
    text: str
    qrels: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetAlignmentReport(BaseModel):
    """Explicit record of dataset counts, exclusions, and qrel-to-document alignment."""

    dataset_name: SupportedDatasetName
    dataset_version: str
    dataset_fingerprint: str
    split: str
    original_doc_count: int
    retained_doc_count: int
    excluded_doc_count: int
    original_query_count: int
    retained_query_count: int
    excluded_query_count: int
    exclusion_reasons: dict[str, int] = Field(default_factory=dict)
    missing_qrel_doc_refs: int = 0
    duplicate_doc_ids: int = 0
    duplicate_query_ids: int = 0


class LoadedBenchmarkSlice(BaseModel):
    """Deterministic, validated slice of a canonical benchmark dataset."""

    dataset_name: SupportedDatasetName
    dataset_version: str
    dataset_fingerprint: str
    slice_seed: int
    documents: list[BenchmarkDocument]
    queries: list[BenchmarkQuery]
    selected_query_ids: list[str]
    alignment: DatasetAlignmentReport


class BenchmarkDatasetAdapter:
    """Read-only adapter loading canonical datasets and validating alignment."""

    def __init__(self, benchmarks_dir: Path | str = "data/benchmarks") -> None:
        self.benchmarks_dir = Path(benchmarks_dir)

    def _dataset_fingerprint(self, dataset_name: SupportedDatasetName) -> tuple[str, str]:
        spec = CANONICAL_DATASET_SPECS[dataset_name]
        integrity = verify_dataset_integrity(dataset_name, benchmarks_dir=self.benchmarks_dir)
        if not integrity.verified:
            raise ValueError(
                f"Dataset '{dataset_name}' failed integrity verification: "
                f"missing={integrity.missing_files}, mismatched={integrity.mismatched_files}"
            )
        fp = hashlib.sha256(canonical_json_dumps(integrity.file_checksums).encode()).hexdigest()
        return spec.version, fp

    def load_slice(
        self,
        dataset_name: SupportedDatasetName,
        *,
        max_queries: int | None = None,
        max_docs: int | None = None,
        seed: int = 42,
    ) -> LoadedBenchmarkSlice:
        """Load a canonical dataset and return a deterministic query/document slice."""
        version, fp = self._dataset_fingerprint(dataset_name)
        ds_dir = self.benchmarks_dir / dataset_name

        if dataset_name in {"scifact", "nfcorpus"}:
            docs, queries, orig_docs, orig_queries, dup_docs, dup_queries, missing_qrels, excl = (
                self._load_beir(ds_dir, dataset_name)
            )
            split = "test"
        elif dataset_name == "rgb":
            docs, queries, orig_docs, orig_queries, dup_docs, dup_queries, missing_qrels, excl = (
                self._load_rgb(ds_dir)
            )
            split = "test"
        elif dataset_name == "multihop_rag":
            docs, queries, orig_docs, orig_queries, dup_docs, dup_queries, missing_qrels, excl = (
                self._load_multihop(ds_dir)
            )
            split = "test"
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

        queries_sorted = sorted(queries, key=lambda q: q.query_id)
        if max_queries is not None and max_queries < len(queries_sorted):
            rng = SeedManager(seed).get_rng(f"slice_{dataset_name}")
            indices = list(range(len(queries_sorted)))
            rng.shuffle(indices)
            chosen_indices = sorted(indices[:max_queries])
            selected_queries = [queries_sorted[i] for i in chosen_indices]
        else:
            selected_queries = queries_sorted

        doc_map = {d.doc_id: d for d in docs}
        if max_docs is not None and max_docs < len(docs):
            required_ids: list[str] = []
            seen_req: set[str] = set()
            for q in selected_queries:
                for did in sorted(q.qrels):
                    if did in doc_map and did not in seen_req:
                        seen_req.add(did)
                        required_ids.append(did)
            remaining_ids = [
                d.doc_id for d in sorted(docs, key=lambda d: d.doc_id) if d.doc_id not in seen_req
            ]
            keep_ids = (required_ids + remaining_ids)[:max_docs]
            selected_docs = [doc_map[did] for did in keep_ids]
        else:
            selected_docs = sorted(docs, key=lambda d: d.doc_id)

        report = DatasetAlignmentReport(
            dataset_name=dataset_name,
            dataset_version=version,
            dataset_fingerprint=fp,
            split=split,
            original_doc_count=orig_docs,
            retained_doc_count=len(docs),
            excluded_doc_count=orig_docs - len(docs),
            original_query_count=orig_queries,
            retained_query_count=len(queries),
            excluded_query_count=orig_queries - len(queries),
            exclusion_reasons=excl,
            missing_qrel_doc_refs=missing_qrels,
            duplicate_doc_ids=dup_docs,
            duplicate_query_ids=dup_queries,
        )
        return LoadedBenchmarkSlice(
            dataset_name=dataset_name,
            dataset_version=version,
            dataset_fingerprint=fp,
            slice_seed=seed,
            documents=selected_docs,
            queries=selected_queries,
            selected_query_ids=[q.query_id for q in selected_queries],
            alignment=report,
        )

    @staticmethod
    def _load_beir(
        ds_dir: Path, dataset_name: str
    ) -> tuple[
        list[BenchmarkDocument],
        list[BenchmarkQuery],
        int,
        int,
        int,
        int,
        int,
        dict[str, int],
    ]:
        con = duckdb.connect(":memory:")
        try:
            corpus_rows = con.execute(
                f"SELECT _id, title, text FROM '{ds_dir / 'corpus.parquet'}'"
            ).fetchall()
            query_rows = con.execute(
                f"SELECT _id, text FROM '{ds_dir / 'queries.parquet'}'"
            ).fetchall()
        finally:
            con.close()

        docs_by_id: dict[str, BenchmarkDocument] = {}
        dup_docs = 0
        for doc_id_raw, title, text in corpus_rows:
            did = str(doc_id_raw)
            if did in docs_by_id:
                dup_docs += 1
                continue
            full_text = f"{title}. {text}" if title else str(text)
            docs_by_id[did] = BenchmarkDocument(
                doc_id=did,
                text=full_text,
                title=str(title) if title else None,
                source_ref=None,
                metadata={"dataset": dataset_name},
            )

        qrels_by_q: dict[str, dict[str, int]] = {}
        missing_qrel_docs = 0
        with (ds_dir / "test_qrels.tsv").open("r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    qid, cid, score_str = str(row[0]), str(row[1]), row[2]
                    score = int(score_str) if score_str.lstrip("-").isdigit() else 1
                    if cid not in docs_by_id:
                        missing_qrel_docs += 1
                    qrels_by_q.setdefault(qid, {})[cid] = score

        queries_by_id: dict[str, BenchmarkQuery] = {}
        dup_queries = 0
        excl: dict[str, int] = {}
        for qid_raw, q_text in query_rows:
            qid = str(qid_raw)
            if qid in queries_by_id:
                dup_queries += 1
                continue
            if qid not in qrels_by_q:
                excl["query_without_test_qrels"] = excl.get("query_without_test_qrels", 0) + 1
                continue
            queries_by_id[qid] = BenchmarkQuery(
                query_id=qid,
                text=str(q_text),
                qrels=qrels_by_q[qid],
                metadata={"dataset": dataset_name},
            )

        return (
            list(docs_by_id.values()),
            list(queries_by_id.values()),
            len(corpus_rows),
            len(query_rows),
            dup_docs,
            dup_queries,
            missing_qrel_docs,
            excl,
        )

    @staticmethod
    def _load_rgb(
        ds_dir: Path,
    ) -> tuple[
        list[BenchmarkDocument],
        list[BenchmarkQuery],
        int,
        int,
        int,
        int,
        int,
        dict[str, int],
    ]:
        docs: list[BenchmarkDocument] = []
        queries: list[BenchmarkQuery] = []
        raw_lines = [
            line
            for line in (ds_dir / "en.json").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for idx, line in enumerate(raw_lines):
            item = json.loads(line)
            qid = f"rgb_{item.get('id', idx)}"
            qrels: dict[str, int] = {}
            for p_idx, pos in enumerate(item.get("positive", [])):
                text = " ".join(pos) if isinstance(pos, list) else str(pos)
                did = f"{qid}_pos_{p_idx}"
                docs.append(
                    BenchmarkDocument(
                        doc_id=did, text=text, metadata={"dataset": "rgb", "polarity": "positive"}
                    )
                )
                qrels[did] = 1
            for n_idx, neg in enumerate(item.get("negative", [])):
                text = " ".join(neg) if isinstance(neg, list) else str(neg)
                did = f"{qid}_neg_{n_idx}"
                docs.append(
                    BenchmarkDocument(
                        doc_id=did, text=text, metadata={"dataset": "rgb", "polarity": "negative"}
                    )
                )
            queries.append(
                BenchmarkQuery(
                    query_id=qid,
                    text=str(item["query"]),
                    qrels=qrels,
                    metadata={"dataset": "rgb", "answer": item.get("answer")},
                )
            )
        return docs, queries, len(docs), len(raw_lines), 0, 0, 0, {}

    @staticmethod
    def _load_multihop(
        ds_dir: Path,
    ) -> tuple[
        list[BenchmarkDocument],
        list[BenchmarkQuery],
        int,
        int,
        int,
        int,
        int,
        dict[str, int],
    ]:
        corpus_raw = json.loads((ds_dir / "corpus.json").read_text(encoding="utf-8"))
        queries_raw = json.loads((ds_dir / "MultiHopRAG.json").read_text(encoding="utf-8"))

        docs_by_id: dict[str, BenchmarkDocument] = {}
        dup_docs = 0
        for doc in corpus_raw:
            did = str(doc["url"])
            if did in docs_by_id:
                dup_docs += 1
                continue
            body = str(doc.get("body", ""))
            title = str(doc.get("title", "")) if doc.get("title") else None
            full_text = f"{title}. {body}" if title else body
            docs_by_id[did] = BenchmarkDocument(
                doc_id=did,
                text=full_text,
                title=title,
                source_ref=str(doc["source"]) if doc.get("source") else None,
                metadata={"dataset": "multihop_rag", "published_at": doc.get("published_at")},
            )

        queries: list[BenchmarkQuery] = []
        missing_qrel_docs = 0
        for idx, item in enumerate(queries_raw):
            qid = f"mhrag_{idx}"
            qrels: dict[str, int] = {}
            for ev in item.get("evidence_list", []):
                url = str(ev.get("url", ""))
                if url:
                    if url not in docs_by_id:
                        missing_qrel_docs += 1
                    qrels[url] = 1
            queries.append(
                BenchmarkQuery(
                    query_id=qid,
                    text=str(item["query"]),
                    qrels=qrels,
                    metadata={
                        "dataset": "multihop_rag",
                        "question_type": item.get("question_type"),
                        "answer": item.get("answer"),
                    },
                )
            )
        return (
            list(docs_by_id.values()),
            queries,
            len(corpus_raw),
            len(queries_raw),
            dup_docs,
            0,
            missing_qrel_docs,
            {},
        )
