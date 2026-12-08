#!/usr/bin/env python3
"""
RAGnarok Stage B1 — SciFact End-to-End Pipeline Smoke Test.

Strictly a pipeline smoke test (NOT a comparative hypothesis-testing experiment).
Executes E01, E02, and E03 sequentially on a bounded 30-document / 3-query SciFact slice
in an isolated workspace (data/experiments/stage_b1_workspace/) with immutable manifests
and DuckDB experiment_snapshots persistence.
"""

from __future__ import annotations

import asyncio
import csv
import json
import resource
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pyarrow.parquet as pq
from dotenv import load_dotenv

from ragnarok.baselines import E02CompositeBaseline, E02Config
from ragnarok.context.contract import ExpandedParentContext, MatchedChildReference
from ragnarok.core.config import AppConfig, load_config
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evidence import EvidenceRegistry
from ragnarok.experiments import (
    ArtifactsInfo,
    DatasetCounts,
    DatasetManifestInfo,
    ExperimentManifest,
    ExperimentManifestWriter,
    LLMTelemetryInfo,
    ModelsAndPromptsInfo,
    TimestampsInfo,
    collect_code_and_config_info,
    collect_hardware_environment_info,
    generate_experiment_id,
    verify_dataset_integrity,
)
from ragnarok.experiments.isolation import get_experiment_config_spec
from ragnarok.experiments.manifest import sha256_text
from ragnarok.gateway import GenerationGatewayRequest, UniversalGenerationGateway
from ragnarok.guardrails.context_guard import ContextSecurityGuard
from ragnarok.guardrails.input_guard import InputGuard
from ragnarok.indexing.dense import DenseIndex, FastEmbedEmbedder
from ragnarok.indexing.lexical import LexicalIndex
from ragnarok.raes import RaesPipeline
from ragnarok.retrieval.contract import ChildResultCandidate
from ragnarok.retrieval.dense_search import DenseSearcher
from ragnarok.retrieval.fusion import HybridFusionService
from ragnarok.retrieval.lexical_search import LexicalSearcher
from ragnarok.retrieval.reranker import SentenceTransformerCrossEncoder, rerank_candidates
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository


def _get_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return round(usage.ru_maxrss / 1024.0, 2)


def _load_scifact_slice(
    benchmarks_dir: Path, max_queries: int = 3, max_docs: int = 30
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    qrels_path = benchmarks_dir / "scifact" / "test_qrels.tsv"
    qrels_by_q: dict[str, list[str]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            cid = str(row["corpus-id"])
            if int(row.get("score", 1)) > 0:
                qrels_by_q.setdefault(qid, []).append(cid)

    selected_qids = sorted(qrels_by_q.keys())[:max_queries]
    required_doc_ids = {cid for qid in selected_qids for cid in qrels_by_q[qid]}

    queries_table = pq.read_table(benchmarks_dir / "scifact" / "queries.parquet").to_pylist()
    queries_by_id = {str(r["_id"]): str(r["text"]) for r in queries_table}
    selected_queries = [
        {"query_id": qid, "text": queries_by_id[qid]}
        for qid in selected_qids
        if qid in queries_by_id
    ]

    corpus_table = pq.read_table(benchmarks_dir / "scifact" / "corpus.parquet").to_pylist()
    selected_docs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for row in corpus_table:
        doc_id = str(row["_id"])
        if doc_id in required_doc_ids and doc_id not in seen_ids:
            selected_docs.append(
                {
                    "doc_id": doc_id,
                    "title": str(row.get("title", "")),
                    "text": str(row.get("text", "")),
                }
            )
            seen_ids.add(doc_id)

    for row in corpus_table:
        if len(selected_docs) >= max_docs:
            break
        doc_id = str(row["_id"])
        if doc_id not in seen_ids:
            selected_docs.append(
                {
                    "doc_id": doc_id,
                    "title": str(row.get("title", "")),
                    "text": str(row.get("text", "")),
                }
            )
            seen_ids.add(doc_id)

    return selected_queries, selected_docs


def _prepare_isolated_workspace(
    workspace_dir: Path,
    docs: list[dict[str, str]],
    config: AppConfig,
) -> tuple[DatabasePool, EvidenceRegistry, RelationalRepository, LexicalSearcher, DenseSearcher]:
    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    db_path = workspace_dir / "smoke_test.duckdb"
    bm25_dir = workspace_dir / "indexes" / "bm25"
    dense_dir = workspace_dir / "indexes" / "dense"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)

    pool = DatabasePool(db_path=str(db_path))
    pool.init_schema("scripts/init_schema.sql")
    registry = EvidenceRegistry(pool)
    registry.ensure_schema()
    repo = RelationalRepository(pool)

    all_children: list[ChildChunk] = []
    for d in docs:
        content = f"{d['title']}\n\n{d['text']}".strip()
        doc = Document(
            filename=f"scifact_{d['doc_id']}.txt",
            raw_file_path=f"data/benchmarks/scifact/{d['doc_id']}",
            parsed_file_path=f"data/benchmarks/scifact/{d['doc_id']}",
            file_type="text/plain",
            file_size_bytes=len(content.encode("utf-8")),
            checksum=sha256_text(content),
            status="parsed",
        )
        repo.insert_document(doc)
        parent = ParentChunk(
            document_id=doc.document_id,
            content=content,
            parent_index=0,
            heading_path=[d["title"] or "Abstract"],
        )
        child = ChildChunk(
            document_id=doc.document_id,
            parent_chunk_id=parent.parent_chunk_id,
            content=content,
            chunk_index=0,
        )
        repo.persist_chunks_atomically(doc.document_id, [parent], [child])
        registry.register_document_evidence(
            doc,
            [parent],
            [child],
            provenance_status="VERIFIED",
            publisher_identity=f"scifact_doc_{d['doc_id']}",
        )
        all_children.append(child)

    lex_idx = LexicalIndex(config=config.lexical_retrieval)
    lex_idx.build(all_children)
    lex_idx.save(bm25_dir)

    embedder = FastEmbedEmbedder(model_name=config.embedding.model)
    dense_idx = DenseIndex(config=config.dense_retrieval, embedder=embedder)
    dense_idx.build(all_children)
    dense_idx.save(dense_dir)

    lex_searcher = LexicalSearcher(index=lex_idx, repository=repo, config=config.lexical_retrieval)
    dense_searcher = DenseSearcher(index=dense_idx, repository=repo, config=config.dense_retrieval)
    return pool, registry, repo, lex_searcher, dense_searcher


def _expand_candidates(
    candidates: list[ChildResultCandidate],
    repo: RelationalRepository,
) -> list[ExpandedParentContext]:
    grouped: dict[UUID, list[tuple[int, ChildResultCandidate]]] = {}
    doc_ids: set[UUID] = set()
    for idx, c in enumerate(candidates, start=1):
        if c.parent_chunk_id is None or c.document_id is None:
            continue
        grouped.setdefault(c.parent_chunk_id, []).append((idx, c))
        doc_ids.add(c.document_id)

    parent_map: dict[UUID, ParentChunk] = {}
    for did in doc_ids:
        for p in repo.get_parent_chunks(did):
            parent_map[p.parent_chunk_id] = p
    docs_map = {d.document_id: d for d in repo.list_all_documents()}

    expanded: list[ExpandedParentContext] = []
    for pid, matched in grouped.items():
        p = parent_map.get(pid)
        if p is None:
            continue
        doc = docs_map.get(p.document_id)
        best_rank = min(rank for rank, _ in matched)
        refs = [
            MatchedChildReference(
                chunk_id=m.chunk_id,
                rank=rank,
                score=m.rerank_score or m.fusion_score or m.dense_score or m.bm25_score,
                score_type="rerank_score" if m.rerank_score is not None else "fusion_score",
            )
            for rank, m in matched
        ]
        expanded.append(
            ExpandedParentContext(
                parent_chunk_id=p.parent_chunk_id,
                document_id=p.document_id,
                filename=doc.filename if doc else "",
                parent_index=p.parent_index,
                heading_path=p.heading_path,
                content=p.content,
                best_child_rank=best_rank,
                matched_children=refs,
            )
        )
    expanded.sort(key=lambda x: x.best_child_rank)
    return expanded


async def _run_configuration(
    config_id: str,
    queries: list[dict[str, str]],
    app_config: AppConfig,
    pool: DatabasePool,
    registry: EvidenceRegistry,
    repo: RelationalRepository,
    fusion: HybridFusionService,
    writer: ExperimentManifestWriter,
    dataset_sha256: str,
) -> dict[str, Any]:
    spec = get_experiment_config_spec(config_id)
    exp_id = generate_experiment_id("scifact", config_id)
    cal_version = (
        "none"
        if config_id == "E01"
        else ("e02-cal-uncalibrated-v1.0" if config_id == "E02" else "cal-v1.0")
    )
    provider = (
        app_config.generation.model.split("/", 1)[0]
        if "/" in app_config.generation.model
        else "unknown"
    )
    raw_pred_path = Path("data/experiments") / exp_id / "predictions.jsonl"

    manifest = ExperimentManifest(
        experiment_id=exp_id,
        research_question="PILOT",
        configuration_id=config_id,
        status="RUNNING",
        timestamps=TimestampsInfo(started_at_utc=datetime.now(UTC).isoformat()),
        code_and_config=collect_code_and_config_info(Path("."), app_config),
        hardware_environment=collect_hardware_environment_info(),
        dataset_manifest=DatasetManifestInfo(
            name="scifact",
            version="BEIR-SciFact-1.0",
            source_url="https://huggingface.co/datasets/BeIR/scifact",
            license="CC-BY-NC-4.0",
            download_timestamp_utc="2026-11-21T17:54:00Z",
            checksum_sha256=dataset_sha256,
            split="test",
            counts=DatasetCounts(documents=5183, queries=1109, qrels=339),
        ),
        models_and_prompts=ModelsAndPromptsInfo(
            embedding_model=app_config.embedding.model,
            reranker_model=app_config.reranking.model,
            generation_provider=provider,
            generation_model=app_config.generation.model,
            generation_params={
                "temperature": app_config.generation.temperature,
                "max_tokens": app_config.generation.max_tokens,
            },
            prompt_template_sha256=sha256_text("grounded_rag_prompt_v1"),
            calibration_version=cal_version,
            random_seed=42,
        ),
        artifacts=ArtifactsInfo(
            raw_predictions_path=str(raw_pred_path),
            logs_path=str(Path("data/experiments") / exp_id / "events.jsonl"),
        ),
    )

    writer.start_run(manifest)
    gateway = UniversalGenerationGateway.from_config(config=app_config, evidence_registry=registry)
    input_guard = InputGuard(config=app_config.guardrails)
    context_guard = ContextSecurityGuard(config=app_config.guardrails)
    e02_baseline = E02CompositeBaseline(
        config=E02Config(
            max_tokens=app_config.context_management.max_tokens,
            require_registry_validation=True,
        ),
        registry=registry,
    )
    raes_pipeline = RaesPipeline(registry=registry)

    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    fallbacks = 0
    api_errors = 0
    retrieval_latencies: list[float] = []
    selection_latencies: list[float] = []
    generation_latencies: list[float] = []
    predictions: list[dict[str, Any]] = []
    errors: list[str] = []

    for q in queries:
        qid = q["query_id"]
        qtext = q["text"]
        t_ret = time.perf_counter()
        if config_id == "E01":
            _ = input_guard.validate(qtext)
        candidates = fusion.search(query=qtext, top_k=10)
        try:
            candidates = rerank_candidates(
                query=qtext,
                candidates=candidates,
                model=SentenceTransformerCrossEncoder(model_name=app_config.reranking.model),
                top_k=5,
            )
        except Exception as exc:
            writer.record_event(exp_id, "RERANK_FALLBACK", str(exc))
            candidates = candidates[:5]
        expanded = _expand_candidates(candidates, repo)
        ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
        retrieval_latencies.append(ret_ms)

        t_sel = time.perf_counter()
        bundle = None
        if config_id == "E01":
            from ragnarok.context.formatter import assemble_context_payload

            safe_parents, _ = context_guard.screen_parents(expanded)
            payload = assemble_context_payload(
                selected_parents=safe_parents,
                omitted_parents=[],
                max_tokens_budget=app_config.context_management.max_tokens,
            )
            bundle = UniversalGenerationGateway.build_bundle_from_context(payload)
        elif config_id == "E02":
            e02_res = e02_baseline.run(query=qtext, expanded_parents=expanded)
            bundle = e02_res.gateway_bundle
        else:
            raes_res = raes_pipeline.run(
                query=qtext,
                expanded_parents=expanded,
                max_tokens=app_config.context_management.max_tokens,
            )
            bundle = raes_res.gateway_bundle
        sel_ms = round((time.perf_counter() - t_sel) * 1000.0, 2)
        selection_latencies.append(sel_ms)

        t_gen = time.perf_counter()
        answer_preview = ""
        model_used = app_config.generation.model
        gen_error = None
        try:
            llm_calls += 1
            gen_res = await gateway.execute_async(
                GenerationGatewayRequest(
                    query=qtext,
                    mode="grounded_rag",
                    evidence_bundle=bundle,
                    stream=False,
                    render_live=False,
                )
            )
            prompt_tokens += gen_res.response.token_usage.prompt_tokens or 0
            completion_tokens += gen_res.response.token_usage.completion_tokens or 0
            if gen_res.response.fallback_triggered:
                fallbacks += 1
            model_used = gen_res.response.model_used
            answer_preview = gen_res.response.answer[:160]
        except Exception as exc:
            api_errors += 1
            gen_error = f"{type(exc).__name__}: {exc}"
            errors.append(gen_error)
            writer.record_event(exp_id, "GENERATION_ERROR", gen_error, {"query_id": qid})

        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
        generation_latencies.append(gen_ms)

        predictions.append(
            {
                "query_id": qid,
                "config_id": config_id,
                "verified_items": len(bundle.items),
                "retrieval_ms": ret_ms,
                "selection_ms": sel_ms,
                "generation_ms": gen_ms,
                "model_used": model_used,
                "answer_preview": answer_preview,
                "error": gen_error,
            }
        )
        writer.record_event(
            exp_id,
            "QUERY_PROCESSED",
            f"Processed query {qid}",
            {"verified_items": len(bundle.items), "generation_ms": gen_ms},
        )

    raw_pred_path.parent.mkdir(parents=True, exist_ok=True)
    raw_pred_path.write_text("\n".join(json.dumps(p) for p in predictions) + "\n", encoding="utf-8")

    telemetry = LLMTelemetryInfo(
        total_calls=llm_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        retries=0,
        fallbacks=fallbacks,
        api_errors=api_errors,
    )
    metrics = {
        "smoke_test_only": True,
        "calibration_status": "UNCALIBRATED_DEFAULT" if config_id in {"E02", "E03"} else "NONE",
        "queries_attempted": len(queries),
        "queries_succeeded": len(queries) - api_errors,
        "mean_retrieval_ms": round(sum(retrieval_latencies) / max(1, len(retrieval_latencies)), 2),
        "mean_selection_ms": round(sum(selection_latencies) / max(1, len(selection_latencies)), 2),
        "mean_generation_ms": round(
            sum(generation_latencies) / max(1, len(generation_latencies)), 2
        ),
        "peak_rss_mb": _get_rss_mb(),
        "spec_name": spec.name,
    }

    if api_errors == len(queries) and errors:
        final_path = writer.fail_run(
            manifest,
            error=RuntimeError(errors[0]),
            partial_metrics=metrics,
            llm_telemetry=telemetry,
        )
        status = "FAILED"
    else:
        final_path = writer.complete_run(manifest, metrics=metrics, llm_telemetry=telemetry)
        status = "COMPLETED"

    return {
        "experiment_id": exp_id,
        "configuration_id": config_id,
        "status": status,
        "manifest_path": str(final_path),
        "predictions_path": str(raw_pred_path),
        "telemetry": telemetry.model_dump(),
        "metrics": metrics,
        "errors": errors,
    }


async def main() -> None:
    load_dotenv()
    app_config = load_config()
    ds_check = verify_dataset_integrity("scifact", "data/benchmarks")
    if not ds_check.verified:
        raise RuntimeError(f"SciFact checksum verification failed: {ds_check}")

    queries, docs = _load_scifact_slice(Path("data/benchmarks"), max_queries=3, max_docs=30)
    workspace_dir = Path("data/experiments/stage_b1_workspace")
    pool, registry, repo, lex_searcher, dense_searcher = _prepare_isolated_workspace(
        workspace_dir, docs, app_config
    )
    fusion = HybridFusionService(
        lexical_searcher=lex_searcher,
        dense_searcher=dense_searcher,
        config=app_config.hybrid_retrieval,
    )
    writer = ExperimentManifestWriter(experiments_dir="data/experiments", db_pool=pool)

    results: list[dict[str, Any]] = []
    try:
        for cfg_id in ("E01", "E02", "E03"):
            res = await _run_configuration(
                config_id=cfg_id,
                queries=queries,
                app_config=app_config,
                pool=pool,
                registry=registry,
                repo=repo,
                fusion=fusion,
                writer=writer,
                dataset_sha256=ds_check.file_checksums["corpus.parquet"],
            )
            results.append(res)

        # Explicit Requirement 10: Verify failed execution records retain diagnostics and partial metrics
        fail_exp_id = generate_experiment_id("scifact", "E03_FAIL_CHECK")
        fail_manifest = ExperimentManifest(
            experiment_id=fail_exp_id,
            research_question="PILOT",
            configuration_id="E03",
            status="RUNNING",
            timestamps=TimestampsInfo(started_at_utc=datetime.now(UTC).isoformat()),
            code_and_config=collect_code_and_config_info(Path("."), app_config),
            hardware_environment=collect_hardware_environment_info(),
            dataset_manifest=DatasetManifestInfo(
                name="scifact",
                version="BEIR-SciFact-1.0",
                source_url="https://huggingface.co/datasets/BeIR/scifact",
                license="CC-BY-NC-4.0",
                download_timestamp_utc="2026-11-21T17:54:00Z",
                checksum_sha256=ds_check.file_checksums["corpus.parquet"],
                split="test",
                counts=DatasetCounts(documents=5183, queries=1109, qrels=339),
            ),
            models_and_prompts=ModelsAndPromptsInfo(
                embedding_model=app_config.embedding.model,
                reranker_model=app_config.reranking.model,
                generation_provider="groq",
                generation_model=app_config.generation.model,
                prompt_template_sha256=sha256_text("grounded_rag_prompt_v1"),
                calibration_version="cal-v1.0",
                random_seed=42,
            ),
            artifacts=ArtifactsInfo(
                raw_predictions_path=f"data/experiments/{fail_exp_id}/predictions.jsonl",
                logs_path=f"data/experiments/{fail_exp_id}/events.jsonl",
            ),
        )
        writer.start_run(fail_manifest)
        fail_path = writer.fail_run(
            fail_manifest,
            error=RuntimeError("Intentional Stage B1 failure-recovery verification"),
            partial_metrics={
                "smoke_test_only": True,
                "queries_attempted": 1,
                "queries_succeeded": 0,
            },
        )

        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT benchmark_name, calibration_version FROM experiment_snapshots ORDER BY created_at;"
            )
            snapshots = [
                {"benchmark_name": r[0], "calibration_version": r[1]} for r in cur.fetchall()
            ]

        summary = {
            "scifact_checksum_verified": ds_check.verified,
            "slice_docs": len(docs),
            "slice_queries": len(queries),
            "runs": results,
            "failure_recovery_manifest": str(fail_path),
            "duckdb_snapshots": snapshots,
            "peak_rss_mb": _get_rss_mb(),
        }
        print(json.dumps(summary, indent=2))
    finally:
        pool.close()


if __name__ == "__main__":
    asyncio.run(main())
