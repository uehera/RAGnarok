"""P6.2 Shared Benchmark Corpus Builders (ACL 2024 RGB and MultiHop-RAG)."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, Field

from ragnarok.core.config import resolve_repo_path


def _norm_hash(text: str) -> str:
    norm = " ".join(unicodedata.normalize("NFKD", text).split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class SharedCorpusDocument(BaseModel):
    document_id: UUID
    content: str
    content_sha256: str
    source_provenance: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SharedCorpusManifest(BaseModel):
    corpus_name: str
    corpus_version: str
    source_sha256: str
    total_raw_passages: int
    unique_documents: int
    duplicate_count: int
    conflict_count: int
    missing_reference_count: int
    leakage_check_passed: bool
    corpus_sha256: str


class SharedCorpusBuildResult(BaseModel):
    documents: list[SharedCorpusDocument]
    query_relevance: dict[str, dict[str, Any]]
    manifest: SharedCorpusManifest
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    missing_references: list[dict[str, Any]] = Field(default_factory=list)


class RGBSharedCorpusBuilder:
    """Constructs a deduplicated shared corpus from ACL 2024 RGB positive/negative passages."""

    corpus_name = "acl_2024_rgb_shared"
    corpus_version = "rgb-shared-v1.0"

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or resolve_repo_path("data/benchmarks/rgb/en.json")

    def build(self) -> SharedCorpusBuildResult:
        raw_bytes = self.path.read_bytes()
        source_sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_text = raw_bytes.decode("utf-8").strip()
        rows = (
            json.loads(raw_text)
            if raw_text.startswith("[")
            else [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        )

        docs_by_hash: dict[str, SharedCorpusDocument] = {}
        query_texts: set[str] = set()
        query_relevance: dict[str, dict[str, Any]] = {}
        conflicts: list[dict[str, Any]] = []
        total_raw = 0
        dup_count = 0

        for row in rows:
            qid = str(row["id"])
            qtext = str(row["query"]).strip()
            query_texts.add(qtext)
            pos_ids: list[str] = []
            neg_ids: list[str] = []

            for label, bucket in (("positive", pos_ids), ("negative", neg_ids)):
                for raw_p in row.get(label, []):
                    ptxt = str(raw_p).strip()
                    if not ptxt:
                        continue
                    total_raw += 1
                    chash = _norm_hash(ptxt)
                    if chash in docs_by_hash:
                        dup_count += 1
                        existing = docs_by_hash[chash]
                        if existing.content != ptxt:
                            existing.metadata["conflict_status"] = "NFKD_WHITESPACE_COLLISION"
                            conflicts.append({"hash": chash, "query_id": qid, "reason": "nfkd_differs_from_exact"})
                        existing.metadata["source_queries"].append({"query_id": qid, "label": label})
                        bucket.append(str(existing.document_id))
                    else:
                        doc_id = uuid5(NAMESPACE_URL, f"rgb://passage/{chash}")
                        docs_by_hash[chash] = SharedCorpusDocument(
                            document_id=doc_id,
                            content=ptxt,
                            content_sha256=chash,
                            source_provenance="acl_2024_rgb",
                            metadata={"source_queries": [{"query_id": qid, "label": label}]},
                        )
                        bucket.append(str(doc_id))

            conflict_qids = {c["query_id"] for c in conflicts}
            query_relevance[qid] = {
                "original_query_id": qid,
                "query": qtext,
                "reference_answer": row.get("answer"),
                "positive_doc_ids": pos_ids,
                "negative_doc_ids": neg_ids,
                "conflict_status": "NFKD_WHITESPACE_COLLISION" if qid in conflict_qids else "CLEAN",
                "pilot_eligible": qid not in conflict_qids,
            }

        docs = sorted(docs_by_hash.values(), key=lambda d: str(d.document_id))
        doc_contents = {d.content for d in docs}
        leakage_ok = len(query_texts.intersection(doc_contents)) == 0
        corpus_sha = hashlib.sha256(
            _canonical_json([{"id": str(d.document_id), "sha": d.content_sha256} for d in docs]).encode("utf-8")
        ).hexdigest()

        manifest = SharedCorpusManifest(
            corpus_name=self.corpus_name,
            corpus_version=self.corpus_version,
            source_sha256=source_sha,
            total_raw_passages=total_raw,
            unique_documents=len(docs),
            duplicate_count=dup_count,
            conflict_count=len(conflicts),
            missing_reference_count=0,
            leakage_check_passed=leakage_ok,
            corpus_sha256=corpus_sha,
        )
        return SharedCorpusBuildResult(
            documents=docs,
            query_relevance=query_relevance,
            manifest=manifest,
            conflicts=conflicts,
        )


class MultiHopSharedCorpusBuilder:
    """Constructs the shared 609-article retrieval corpus for MultiHop-RAG."""

    corpus_name = "multihop_rag_shared"
    corpus_version = "multihop-shared-v1.0"

    def __init__(
        self,
        corpus_path: Path | None = None,
        queries_path: Path | None = None,
    ) -> None:
        self.corpus_path = corpus_path or resolve_repo_path("data/benchmarks/multihop_rag/corpus.json")
        self.queries_path = queries_path or resolve_repo_path("data/benchmarks/multihop_rag/MultiHopRAG.json")

    def build(self) -> SharedCorpusBuildResult:
        corpus_bytes = self.corpus_path.read_bytes()
        queries_bytes = self.queries_path.read_bytes()
        source_sha = hashlib.sha256(corpus_bytes + queries_bytes).hexdigest()

        articles = json.loads(corpus_bytes.decode("utf-8"))
        queries = json.loads(queries_bytes.decode("utf-8"))

        docs_by_url: dict[str, SharedCorpusDocument] = {}
        conflicts: list[dict[str, Any]] = []
        dup_count = 0

        for idx, art in enumerate(articles):
            url = str(art.get("url", "")).strip()
            body = str(art.get("body", "")).strip()
            if not url or not body:
                conflicts.append({"index": idx, "reason": "missing_url_or_body"})
                continue
            if url in docs_by_url:
                dup_count += 1
                conflicts.append({"index": idx, "url": url, "reason": "duplicate_url"})
                continue
            doc_id = uuid5(NAMESPACE_URL, f"multihop://article/{hashlib.sha256(url.encode('utf-8')).hexdigest()}")
            docs_by_url[url] = SharedCorpusDocument(
                document_id=doc_id,
                content=body,
                content_sha256=_norm_hash(body),
                source_provenance="multihop_rag_corpus",
                metadata={
                    "article_index": idx,
                    "url": url,
                    "title": art.get("title"),
                    "source": art.get("source"),
                    "category": art.get("category"),
                    "published_at": art.get("published_at"),
                },
            )

        query_relevance: dict[str, dict[str, Any]] = {}
        missing_refs: list[dict[str, Any]] = []
        query_texts: set[str] = set()

        for qidx, qrow in enumerate(queries):
            qtext = str(qrow["query"]).strip()
            query_texts.add(qtext)
            qhash = hashlib.sha256(qtext.encode("utf-8")).hexdigest()[:12]
            qid = f"multihop:{qidx}:{qhash}"
            ev_doc_ids: list[str] = []
            for ev in qrow.get("evidence_list", []):
                ev_url = str(ev.get("url", "")).strip()
                if ev_url not in docs_by_url:
                    missing_refs.append({"query_id": qid, "url": ev_url})
                else:
                    ev_doc_ids.append(str(docs_by_url[ev_url].document_id))

            query_relevance[qid] = {
                "original_query_id": qid,
                "query": qtext,
                "question_type": qrow.get("question_type"),
                "reference_answer": qrow.get("answer"),
                "evidence_list": qrow.get("evidence_list", []),
                "evidence_doc_ids": ev_doc_ids,
            }

        docs = sorted(docs_by_url.values(), key=lambda d: str(d.document_id))
        leakage_ok = len(query_texts.intersection({d.content for d in docs})) == 0
        corpus_sha = hashlib.sha256(
            _canonical_json([{"id": str(d.document_id), "sha": d.content_sha256} for d in docs]).encode("utf-8")
        ).hexdigest()

        manifest = SharedCorpusManifest(
            corpus_name=self.corpus_name,
            corpus_version=self.corpus_version,
            source_sha256=source_sha,
            total_raw_passages=len(articles),
            unique_documents=len(docs),
            duplicate_count=dup_count,
            conflict_count=len(conflicts),
            missing_reference_count=len(missing_refs),
            leakage_check_passed=leakage_ok,
            corpus_sha256=corpus_sha,
        )
        return SharedCorpusBuildResult(
            documents=docs,
            query_relevance=query_relevance,
            manifest=manifest,
            conflicts=conflicts,
            missing_references=missing_refs,
        )
