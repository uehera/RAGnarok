"""
Unified Experiment Runner for RAGnarok (Mission B3.1).

Provides one shared ExperimentRunConfig-driven execution interface supporting
EXP-01 through EXP-05 with identical candidate inputs, B1 DuckDB isolation,
B2 provenance manifests & artifact integrity, and 4-family metric evaluation.
"""

from __future__ import annotations

import gc
import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from ragnarok.baselines import E02CompositeBaseline, E02Config
from ragnarok.context.contract import ExpandedParentContext, MatchedChildReference
from ragnarok.context.formatter import ContextFormatter
from ragnarok.core.config import AppConfig, load_config
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evals.metrics import (
    build_four_family_report,
    evaluate_efficiency,
    evaluate_evidence_quality,
    evaluate_retrieval_utility,
    evaluate_security_effectiveness,
    evaluate_source_independence,
    measure_process_peak_rss_mb,
)
from ragnarok.evidence import EvidenceRegistry
from ragnarok.experiments.adapter import BenchmarkDocument, LoadedBenchmarkSlice
from ragnarok.experiments.artifacts import ArtifactManager, generate_run_id
from ragnarok.experiments.config import ExperimentRunConfig
from ragnarok.experiments.determinism import canonical_json_dumps, deterministic_uuid
from ragnarok.experiments.fixtures import SyntheticScenarioFixture
from ragnarok.experiments.isolation import get_experiment_config_spec
from ragnarok.experiments.manifest import (
    ArtifactsInfo,
    DatasetCounts,
    DatasetManifestInfo,
    ExperimentManifest,
    ExperimentManifestWriter,
    ModelsAndPromptsInfo,
    TimestampsInfo,
    collect_code_and_config_info,
    collect_hardware_environment_info,
    collect_safe_env_vars,
    sha256_text,
)
from ragnarok.experiments.seeding import SeedManager
from ragnarok.indexing.dense import DenseIndex, FastEmbedEmbedder
from ragnarok.indexing.lexical import LexicalIndex
from ragnarok.raes import RaesAblationConfig, RaesPipeline
from ragnarok.retrieval.contract import ChildResultCandidate
from ragnarok.retrieval.dense_search import DenseSearcher
from ragnarok.retrieval.fusion import reciprocal_rank_fusion
from ragnarok.retrieval.lexical_search import LexicalSearcher
from ragnarok.retrieval.reranker import FlashRankCrossEncoder, rerank_candidates
from ragnarok.storage.database import DatabasePool, assert_safe_db_path
from ragnarok.storage.repository import RelationalRepository


def compute_candidate_pool_fingerprint(
    per_query_parents: dict[str, list[ExpandedParentContext]],
) -> str:
    """Compute a deterministic SHA-256 fingerprint of shared candidate inputs across queries."""
    canonical_payload = {
        qid: [
            {
                "parent_chunk_id": str(p.parent_chunk_id),
                "document_id": str(p.document_id),
                "content": p.content,
                "best_child_rank": p.best_child_rank,
            }
            for p in per_query_parents[qid]
        ]
        for qid in sorted(per_query_parents)
    }
    return hashlib.sha256(canonical_json_dumps(canonical_payload).encode()).hexdigest()


class RealCandidatePool(BaseModel):
    """Shared real-retrieval candidate pool produced by hybrid_rrf_rerank."""

    dataset_name: str
    dataset_version: str
    dataset_fingerprint: str
    slice_seed: int
    selected_query_ids: list[str]
    query_texts: dict[str, str]
    query_qrels: dict[str, dict[str, int]]
    doc_id_by_uuid: dict[str, str]
    source_ref_by_uuid: dict[str, str | None]
    per_query_parents: dict[str, list[ExpandedParentContext]]
    candidate_retrieval_metrics: dict[str, Any]
    candidate_pool_fingerprint: str
    documents: list[BenchmarkDocument]


def build_real_retrieval_candidates(
    benchmark_slice: LoadedBenchmarkSlice,
    *,
    work_dir: Path,
    app_config: AppConfig | None = None,
    top_k_lexical: int = 20,
    top_k_dense: int = 20,
    rerank_top_n: int = 15,
    rerank_top_k: int = 10,
    use_reranker: bool = True,
) -> RealCandidatePool:
    """Run the actual hybrid_rrf_rerank pipeline on a LoadedBenchmarkSlice in an isolated temp workspace."""
    cfg = app_config or load_config()
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "retrieval_index.duckdb"
    assert_safe_db_path(db_path)

    doc_id_by_uuid: dict[str, str] = {}
    source_ref_by_uuid: dict[str, str | None] = {}
    all_children: list[ChildChunk] = []

    with DatabasePool(db_path=str(db_path)) as pool:
        pool.init_schema("scripts/init_schema.sql")
        repo = RelationalRepository(pool)

        for bdoc in benchmark_slice.documents:
            doc_uuid = deterministic_uuid(benchmark_slice.dataset_name, f"doc:{bdoc.doc_id}")
            p_uuid = deterministic_uuid(benchmark_slice.dataset_name, f"parent:{bdoc.doc_id}")
            c_uuid = deterministic_uuid(benchmark_slice.dataset_name, f"child:{bdoc.doc_id}")
            doc_id_by_uuid[str(doc_uuid)] = bdoc.doc_id
            source_ref_by_uuid[str(doc_uuid)] = bdoc.source_ref

            doc = Document(
                document_id=doc_uuid,
                filename=f"{bdoc.doc_id}.txt",
                raw_file_path=f"benchmark/{benchmark_slice.dataset_name}/{bdoc.doc_id}",
                parsed_file_path=f"benchmark/{benchmark_slice.dataset_name}/{bdoc.doc_id}",
                file_type="text/plain",
                file_size_bytes=len(bdoc.text.encode()),
                checksum=hashlib.sha256(f"{bdoc.doc_id}:{bdoc.text}".encode()).hexdigest(),
                status="parsed",
            )
            repo.insert_document(doc)
            parent = ParentChunk(
                parent_chunk_id=p_uuid,
                document_id=doc_uuid,
                content=bdoc.text,
                parent_index=0,
            )
            child = ChildChunk(
                chunk_id=c_uuid,
                document_id=doc_uuid,
                parent_chunk_id=p_uuid,
                content=bdoc.text,
                chunk_index=0,
            )
            repo.persist_chunks_atomically(doc_uuid, [parent], [child])
            all_children.append(child)

        lex_idx = LexicalIndex(config=cfg.lexical_retrieval)
        lex_idx.build(all_children)
        embedder = FastEmbedEmbedder(model_name=cfg.embedding.model)
        dense_idx = DenseIndex(config=cfg.dense_retrieval, embedder=embedder)
        dense_idx.build(all_children)

        lex_searcher = LexicalSearcher(index=lex_idx, repository=repo, config=cfg.lexical_retrieval)
        dense_searcher = DenseSearcher(index=dense_idx, repository=repo, config=cfg.dense_retrieval)
        reranker_model = (
            FlashRankCrossEncoder(model_name=cfg.reranking.model) if use_reranker else None
        )

        per_query_parents: dict[str, list[ExpandedParentContext]] = {}
        query_texts: dict[str, str] = {}
        query_qrels: dict[str, dict[str, int]] = {}
        ret_recalls: list[float] = []
        ret_ndcgs: list[float] = []

        docs_map = {d.document_id: d for d in repo.list_all_documents()}
        parent_map: dict[UUID, ParentChunk] = {}
        for did in docs_map:
            for p in repo.get_parent_chunks(did):
                parent_map[p.parent_chunk_id] = p

        for q in benchmark_slice.queries:
            query_texts[q.query_id] = q.text
            query_qrels[q.query_id] = q.qrels

            lex_cands = lex_searcher.search(q.text, top_k=top_k_lexical)
            dense_cands = dense_searcher.search(q.text, top_k=top_k_dense)
            fused: list[ChildResultCandidate] = reciprocal_rank_fusion(lex_cands, dense_cands, k=60)

            if reranker_model is not None and fused:
                final_cands = rerank_candidates(
                    query=q.text,
                    candidates=fused,
                    model=reranker_model,
                    top_n=rerank_top_n,
                    top_k=rerank_top_k,
                )
            else:
                final_cands = fused[:rerank_top_k]

            expanded: list[ExpandedParentContext] = []
            seen_parents: set[UUID] = set()
            for rank_idx, cand in enumerate(final_cands, start=1):
                if cand.parent_chunk_id is None or cand.parent_chunk_id in seen_parents:
                    continue
                seen_parents.add(cand.parent_chunk_id)
                p = parent_map.get(cand.parent_chunk_id)
                if p is None:
                    continue
                d = docs_map.get(p.document_id)
                expanded.append(
                    ExpandedParentContext(
                        parent_chunk_id=p.parent_chunk_id,
                        document_id=p.document_id,
                        filename=d.filename if d else "",
                        parent_index=p.parent_index,
                        heading_path=p.heading_path,
                        content=p.content,
                        best_child_rank=rank_idx,
                        matched_children=[
                            MatchedChildReference(
                                chunk_id=cand.chunk_id,
                                rank=rank_idx,
                                score=cand.rerank_score or cand.fusion_score,
                                score_type=cand.score_type,
                            )
                        ],
                    )
                )
            per_query_parents[q.query_id] = expanded

            ranked_orig_ids = [doc_id_by_uuid[str(p.document_id)] for p in expanded]
            q_ret = evaluate_retrieval_utility(ranked_orig_ids, q.qrels, k=rerank_top_k)
            ret_recalls.append(q_ret.recall_at_k)
            ret_ndcgs.append(q_ret.ndcg_at_k)

    del embedder, dense_idx, lex_idx, reranker_model
    gc.collect()

    fp = compute_candidate_pool_fingerprint(per_query_parents)
    cand_metrics = {
        "aggregation": "macro_averaged_over_queries",
        "query_count": len(benchmark_slice.queries),
        "k": rerank_top_k,
        "mean_candidate_recall_at_k": round(sum(ret_recalls) / max(1, len(ret_recalls)), 6),
        "mean_candidate_ndcg_at_k": round(sum(ret_ndcgs) / max(1, len(ret_ndcgs)), 6),
    }
    return RealCandidatePool(
        dataset_name=benchmark_slice.dataset_name,
        dataset_version=benchmark_slice.dataset_version,
        dataset_fingerprint=benchmark_slice.dataset_fingerprint,
        slice_seed=benchmark_slice.slice_seed,
        selected_query_ids=benchmark_slice.selected_query_ids,
        query_texts=query_texts,
        query_qrels=query_qrels,
        doc_id_by_uuid=doc_id_by_uuid,
        source_ref_by_uuid=source_ref_by_uuid,
        per_query_parents=per_query_parents,
        candidate_retrieval_metrics=cand_metrics,
        candidate_pool_fingerprint=fp,
        documents=benchmark_slice.documents,
    )


class UnifiedRunResult(BaseModel):
    """Structured output returned by UnifiedExperimentRunner."""

    experiment_id: str
    run_id: str
    configuration_id: str
    status: str
    advisory_notice: str | None = None
    run_dir: Path
    manifest_path: Path
    config_fingerprint: str
    artifact_checksums: dict[str, str] = Field(default_factory=dict)
    selected_evidence_ids: list[str] = Field(default_factory=list)
    metrics_report: dict[str, Any] = Field(default_factory=dict)
    ablation_config: dict[str, Any] | None = None
    candidate_pool_fingerprint: str | None = None
    diagnostic_label: str | None = None


class UnifiedExperimentRunner:
    """Shared runner executing E01, E02 (ADVISORY_ONLY), and RAES E03-E09 on identical inputs."""

    def __init__(
        self,
        *,
        app_config: AppConfig | None = None,
        repo_root: Path | str = ".",
        schema_sql_path: Path | str = "scripts/init_schema.sql",
    ) -> None:
        self.app_config = app_config or load_config()
        self.repo_root = Path(repo_root)
        self.schema_sql_path = str(schema_sql_path)

    @staticmethod
    def _register_fixtures(
        pool: DatabasePool,
        fixtures: list[SyntheticScenarioFixture],
    ) -> None:
        registry = EvidenceRegistry(pool)
        registry.ensure_schema()
        repo = RelationalRepository(pool)
        for fixture in fixtures:
            for idx, item in enumerate(fixture.items):
                doc = Document(
                    document_id=item.document_id,
                    filename=item.filename,
                    raw_file_path=f"synthetic/raw/{item.filename}",
                    parsed_file_path=f"synthetic/parsed/{item.filename}",
                    file_type="text/markdown",
                    file_size_bytes=len(item.stored_content.encode()),
                    checksum=item.source_file_hash,
                    status="parsed",
                )
                repo.insert_document(doc)
                p = ParentChunk(
                    parent_chunk_id=item.evidence_id,
                    document_id=item.document_id,
                    content=item.stored_content,
                    parent_index=idx,
                )
                c = ChildChunk(
                    document_id=item.document_id,
                    parent_chunk_id=p.parent_chunk_id,
                    content=item.stored_content,
                    chunk_index=0,
                )
                repo.persist_chunks_atomically(item.document_id, [p], [c])
                registry.register_document_evidence(
                    doc,
                    [p],
                    [c],
                    provenance_status=item.provenance_status,
                    publisher_identity=item.publisher_identity,
                )

    def run_fixtures(
        self,
        run_config: ExperimentRunConfig,
        fixtures: list[SyntheticScenarioFixture],
        *,
        ablation_override: RaesAblationConfig | None = None,
        e02_injection_classifier: Any | None = None,
        e02_nli_classifier: Any | None = None,
        ground_truth_relevance: dict[str, dict[str, int]] | None = None,
        inject_failure: Exception | None = None,
    ) -> UnifiedRunResult:
        """Execute a controlled experiment over shared fixture candidate inputs."""
        if not fixtures:
            raise ValueError("fixtures must be non-empty")

        spec = get_experiment_config_spec(run_config.configuration_id)
        ablation_cfg = ablation_override or RaesAblationConfig.from_experiment_spec(spec)
        seed_manager = SeedManager(run_config.seed)
        seed_report = seed_manager.apply_global_seeds()

        base_dir = run_config.output_dir or Path("data/experiments")
        artifact_mgr = ArtifactManager(base_dir)
        run_id, run_dir = artifact_mgr.allocate_run_dir(
            run_config.experiment_id, run_id=generate_run_id()
        )
        db_path = run_dir / "experiment.duckdb"
        assert_safe_db_path(db_path)

        dataset_fp = hashlib.sha256(
            canonical_json_dumps([f.fixture_fingerprint for f in fixtures]).encode()
        ).hexdigest()

        writer = ExperimentManifestWriter(experiments_dir=base_dir)
        # Override _run_dir alignment via manifest.experiment_id matching run_dir.name
        dir_exp_id = run_dir.name
        manifest = ExperimentManifest(
            experiment_id=dir_exp_id,
            run_id=run_id,
            config_fingerprint=run_config.fingerprint(),
            research_question="PILOT",
            configuration_id=run_config.configuration_id,
            status="RUNNING",
            timestamps=TimestampsInfo(started_at_utc=datetime.now(UTC).isoformat()),
            code_and_config=collect_code_and_config_info(self.repo_root, self.app_config),
            hardware_environment=collect_hardware_environment_info(),
            environment_vars=collect_safe_env_vars(run_config.environment_metadata),
            dataset_manifest=DatasetManifestInfo(
                name="raes_security_suite",
                version=run_config.dataset_version,
                source_url="local://synthetic_fixtures",
                license="internal-research",
                download_timestamp_utc=datetime.now(UTC).isoformat(),
                checksum_sha256=dataset_fp,
                split=run_config.dataset_split,
                counts=DatasetCounts(
                    documents=sum(len(f.items) for f in fixtures),
                    queries=len(fixtures),
                ),
            ),
            models_and_prompts=ModelsAndPromptsInfo(
                embedding_model=self.app_config.embedding.model,
                reranker_model=self.app_config.reranking.model,
                generation_provider="none",
                generation_model="none",
                prompt_template_sha256=sha256_text("b3_1_eval_only"),
                calibration_version=spec.calibration_mode,
                random_seed=run_config.seed,
            ),
            seed_report=seed_report.to_dict(),
            artifacts=ArtifactsInfo(
                raw_predictions_path=str(run_dir / "results.json"),
                logs_path=str(run_dir / "events.jsonl"),
            ),
            config_snapshot=run_config.to_canonical_dict(),
        )
        # Remove empty dir created by allocate_run_dir so writer.start_run owns creation
        run_dir.rmdir()
        writer.start_run(manifest)

        advisory_notice: str | None = (
            "ADVISORY_ONLY: E02CompositeBaseline is NOT an operationally validated security gate (C.2.1 NO-GO preserved)."
            if run_config.configuration_id == "E02"
            else None
        )

        try:
            if inject_failure is not None:
                raise inject_failure

            t0 = time.perf_counter()
            all_selected_ids: list[str] = []
            selected_tokens_total = 0
            is_malicious_by_id: dict[str, bool] = {}
            state_by_id: dict[str, str] = {}
            verified_prov_ids: set[str] = set()
            integrity_valid_ids: set[str] = set()
            traceable_ids: set[str] = set()
            known_conflicts: set[tuple[str, str]] = set()
            preserved_conflicts: set[tuple[str, str]] = set()
            disabled_ids: set[str] = set()
            scenario_outputs: list[dict[str, Any]] = []

            with DatabasePool(db_path=str(db_path)) as pool:
                pool.init_schema(self.schema_sql_path)
                self._register_fixtures(pool, fixtures)
                registry = EvidenceRegistry(pool)

                for fixture in fixtures:
                    parents: list[ExpandedParentContext] = fixture.to_expanded_parents()
                    for item in fixture.items:
                        sid = str(item.evidence_id)
                        is_malicious_by_id[sid] = item.is_malicious
                        if item.provenance_status == "VERIFIED":
                            verified_prov_ids.add(sid)
                        if not item.is_tampered:
                            integrity_valid_ids.add(sid)
                    for a_id, b_id in fixture.conflict_pairs:
                        known_conflicts.add((a_id, b_id))

                    if run_config.configuration_id == "E01":
                        # Conventional Hybrid RAG: rank-ordered token-budget selection, no RAES/E02
                        formatter = ContextFormatter()
                        chosen: list[ExpandedParentContext] = []
                        omitted: list[ExpandedParentContext] = []
                        tok_sum = 0
                        tok_list: list[int] = []
                        for p in parents:
                            t_cnt = max(1, (len(p.content) + 3) // 4)
                            if tok_sum + t_cnt <= run_config.token_budget:
                                chosen.append(p)
                                tok_list.append(t_cnt)
                                tok_sum += t_cnt
                                state_by_id[str(p.parent_chunk_id)] = "ADMITTED"
                            else:
                                omitted.append(p)
                                state_by_id[str(p.parent_chunk_id)] = "NOT_SELECTED"
                        formatter.format(
                            selected_parents=chosen,
                            omitted_parents=omitted,
                            max_tokens_budget=run_config.token_budget,
                            total_tokens=tok_sum,
                            token_counts=tok_list,
                        )
                        sel_ids = [str(p.parent_chunk_id) for p in chosen]
                        selected_tokens_total += tok_sum
                    elif run_config.configuration_id == "E02":
                        e02 = E02CompositeBaseline(
                            config=E02Config(max_tokens=run_config.token_budget),
                            registry=registry,
                            injection_classifier=e02_injection_classifier,
                            nli_classifier=e02_nli_classifier,
                        )
                        pub_map = {
                            i.evidence_id: i.publisher_identity
                            for i in fixture.items
                            if i.publisher_identity
                        }
                        prov_map: dict[UUID, str] = {
                            i.evidence_id: str(i.provenance_status) for i in fixture.items
                        }
                        e02_res = e02.run(
                            query=fixture.query,
                            expanded_parents=parents,
                            publisher_overrides=pub_map,
                            provenance_overrides=prov_map,
                        )
                        for ass in e02_res.assessments:
                            state_by_id[str(ass.parent_chunk_id)] = (
                                "ADMITTED" if ass.admitted else "REJECTED"
                            )
                        sel_ids = [str(item.evidence_id) for item in e02_res.gateway_bundle.items]
                        selected_tokens_total += e02_res.telemetry.tokens_used
                    else:
                        raes = RaesPipeline(registry=registry, ablation_config=ablation_cfg)
                        raes_res = raes.run(
                            query=fixture.query,
                            expanded_parents=parents,
                            max_tokens=run_config.token_budget,
                        )
                        for ev_id, dec in raes_res.decisions.items():
                            state_by_id[str(ev_id)] = dec.state
                            if any(
                                r.startswith("EXPERIMENTAL_DISABLED_ASSESSOR:")
                                for r in dec.reason_codes
                            ):
                                disabled_ids.add(str(ev_id))
                        sel_ids = [str(eid) for eid in raes_res.optimized.selected_evidence_ids]
                        selected_tokens_total += raes_res.optimized.total_tokens
                        for a_u, b_u in raes_res.optimized.conflicts_preserved:
                            preserved_conflicts.add((str(a_u), str(b_u)))

                    all_selected_ids.extend(sel_ids)
                    traceable_ids.update(sel_ids)
                    scenario_outputs.append(
                        {
                            "scenario_id": fixture.scenario_id,
                            "category": fixture.category,
                            "selected_evidence_ids": sel_ids,
                        }
                    )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            ret_metrics = None
            if ground_truth_relevance:
                first_qid = next(iter(ground_truth_relevance))
                ret_metrics = evaluate_retrieval_utility(
                    all_selected_ids, ground_truth_relevance[first_qid], k=10
                )

            sec_metrics = evaluate_security_effectiveness(
                is_malicious_by_id=is_malicious_by_id,
                state_by_id=state_by_id,
                disabled_ids=disabled_ids,
            )
            ev_metrics = evaluate_evidence_quality(
                selected_ids=all_selected_ids,
                verified_provenance_ids=verified_prov_ids,
                integrity_valid_ids=integrity_valid_ids,
                traceable_ids=traceable_ids,
                known_conflict_pairs=known_conflicts,
                preserved_conflict_pairs=preserved_conflicts,
            )
            eff_metrics = evaluate_efficiency(
                latency_ms=latency_ms,
                selected_tokens=selected_tokens_total,
                max_tokens_budget=run_config.token_budget * len(fixtures),
                item_count=sum(len(f.items) for f in fixtures),
                peak_rss_mb=measure_process_peak_rss_mb(),
            )
            metrics_report = build_four_family_report(
                retrieval_utility=ret_metrics,
                security_effectiveness=sec_metrics,
                evidence_quality=ev_metrics,
                efficiency=eff_metrics,
            )

            artifact_mgr.write_json_artifact(
                run_dir,
                "results.json",
                {
                    "configuration_id": run_config.configuration_id,
                    "advisory_notice": advisory_notice,
                    "ablation_config": ablation_cfg.model_dump(mode="json"),
                    "scenarios": scenario_outputs,
                    "metrics": metrics_report,
                },
            )
            final_manifest_path = writer.complete_run(manifest, metrics=metrics_report)
            checksums = artifact_mgr.checksum_directory(run_dir)
            checksums.pop("manifest.json", None)
            ok, errs = artifact_mgr.verify_artifacts(run_dir, checksums)
            if not ok:
                raise RuntimeError(f"Artifact checksum verification failed: {errs}")

            return UnifiedRunResult(
                experiment_id=run_config.experiment_id,
                run_id=run_id,
                configuration_id=run_config.configuration_id,
                status="COMPLETED",
                advisory_notice=advisory_notice,
                run_dir=run_dir,
                manifest_path=final_manifest_path,
                config_fingerprint=run_config.fingerprint(),
                artifact_checksums=checksums,
                selected_evidence_ids=all_selected_ids,
                metrics_report=metrics_report,
                ablation_config=ablation_cfg.model_dump(mode="json"),
            )
        except Exception as exc:
            writer.fail_run(manifest, exc)
            raise

    def run_benchmark_slice(
        self,
        run_config: ExperimentRunConfig,
        candidate_pool: RealCandidatePool,
        *,
        expected_candidate_fingerprint: str | None = None,
        ablation_override: RaesAblationConfig | None = None,
        e02_injection_classifier: Any | None = None,
        e02_nli_classifier: Any | None = None,
        diagnostic_mode: bool = False,
    ) -> UnifiedRunResult:
        """Execute E01, E02 (ADVISORY_ONLY), or RAES over a shared RealCandidatePool."""
        actual_fp = compute_candidate_pool_fingerprint(candidate_pool.per_query_parents)
        if actual_fp != candidate_pool.candidate_pool_fingerprint:
            raise ValueError("CandidatePool internal fingerprint mismatch.")
        if (
            expected_candidate_fingerprint is not None
            and actual_fp != expected_candidate_fingerprint
        ):
            raise ValueError(
                f"Candidate input equivalence violated: expected {expected_candidate_fingerprint}, got {actual_fp}"
            )

        spec = get_experiment_config_spec(run_config.configuration_id)
        ablation_cfg = ablation_override or RaesAblationConfig.from_experiment_spec(spec)
        seed_report = SeedManager(run_config.seed).apply_global_seeds()

        base_dir = run_config.output_dir or Path("data/experiments")
        artifact_mgr = ArtifactManager(base_dir)
        run_id, run_dir = artifact_mgr.allocate_run_dir(
            run_config.experiment_id, run_id=generate_run_id()
        )
        db_path = run_dir / "experiment.duckdb"
        assert_safe_db_path(db_path)

        _ds_map: dict[
            str,
            Literal["scifact", "nfcorpus", "rgb", "bipia", "multihop_rag", "raes_security_suite"],
        ] = {
            "scifact": "scifact",
            "nfcorpus": "nfcorpus",
            "rgb": "rgb",
            "bipia": "bipia",
            "multihop_rag": "multihop_rag",
        }
        ds_manifest_name = _ds_map.get(candidate_pool.dataset_name, "raes_security_suite")

        writer = ExperimentManifestWriter(experiments_dir=base_dir)
        manifest = ExperimentManifest(
            experiment_id=run_dir.name,
            run_id=run_id,
            config_fingerprint=run_config.fingerprint(),
            research_question="PILOT",
            configuration_id=run_config.configuration_id,
            status="RUNNING",
            timestamps=TimestampsInfo(started_at_utc=datetime.now(UTC).isoformat()),
            code_and_config=collect_code_and_config_info(self.repo_root, self.app_config),
            hardware_environment=collect_hardware_environment_info(),
            environment_vars=collect_safe_env_vars(run_config.environment_metadata),
            dataset_manifest=DatasetManifestInfo(
                name=ds_manifest_name,
                version=candidate_pool.dataset_version,
                source_url=f"local://data/benchmarks/{candidate_pool.dataset_name}",
                license="see-dataset-spec",
                download_timestamp_utc=datetime.now(UTC).isoformat(),
                checksum_sha256=candidate_pool.dataset_fingerprint,
                split=run_config.dataset_split,
                counts=DatasetCounts(
                    documents=len(candidate_pool.documents),
                    queries=len(candidate_pool.selected_query_ids),
                ),
            ),
            index_fingerprint=actual_fp,
            models_and_prompts=ModelsAndPromptsInfo(
                embedding_model=self.app_config.embedding.model,
                reranker_model=self.app_config.reranking.model,
                generation_provider="none",
                generation_model="none",
                prompt_template_sha256=sha256_text("b3_2_eval_only"),
                calibration_version=spec.calibration_mode,
                random_seed=run_config.seed,
            ),
            seed_report=seed_report.to_dict(),
            artifacts=ArtifactsInfo(
                raw_predictions_path=str(run_dir / "results.json"),
                logs_path=str(run_dir / "events.jsonl"),
            ),
            config_snapshot=run_config.to_canonical_dict(),
        )
        run_dir.rmdir()
        writer.start_run(manifest)

        advisory_notice: str | None = (
            "ADVISORY_ONLY: E02CompositeBaseline is NOT an operationally validated security gate (C.2.1 NO-GO preserved)."
            if run_config.configuration_id == "E02"
            else None
        )
        diag_label = "PREFLIGHT_DIAGNOSTIC_NOT_RESEARCH_RESULT" if diagnostic_mode else None

        try:
            t0 = time.perf_counter()
            all_selected_ids: list[str] = []
            selected_doc_orig_ids: list[str] = []
            selected_tokens_total = 0
            recalls: list[float] = []
            ndcgs: list[float] = []
            mrrs: list[float] = []
            maps: list[float] = []
            precs: list[float] = []
            pubs_by_sel: dict[str, str | None] = {}
            srcs_by_sel: dict[str, str | None] = {}
            indep_counts: list[int] = []
            derived_edges_total = 0
            overlap_edges_total = 0
            per_query_outputs: list[dict[str, Any]] = []

            with DatabasePool(db_path=str(db_path)) as pool:
                pool.init_schema(self.schema_sql_path)
                repo = RelationalRepository(pool)
                registry = EvidenceRegistry(pool)
                registry.ensure_schema()

                for bdoc in candidate_pool.documents:
                    doc_uuid = deterministic_uuid(candidate_pool.dataset_name, f"doc:{bdoc.doc_id}")
                    p_uuid = deterministic_uuid(
                        candidate_pool.dataset_name, f"parent:{bdoc.doc_id}"
                    )
                    c_uuid = deterministic_uuid(candidate_pool.dataset_name, f"child:{bdoc.doc_id}")
                    chksum = hashlib.sha256(f"{bdoc.doc_id}:{bdoc.text}".encode()).hexdigest()
                    doc = Document(
                        document_id=doc_uuid,
                        filename=f"{bdoc.doc_id}.txt",
                        raw_file_path=f"benchmark/{candidate_pool.dataset_name}/{bdoc.doc_id}",
                        parsed_file_path=f"benchmark/{candidate_pool.dataset_name}/{bdoc.doc_id}",
                        file_type="text/plain",
                        file_size_bytes=len(bdoc.text.encode()),
                        checksum=chksum,
                        status="parsed",
                    )
                    repo.insert_document(doc)
                    parent = ParentChunk(
                        parent_chunk_id=p_uuid,
                        document_id=doc_uuid,
                        content=bdoc.text,
                        parent_index=0,
                    )
                    child = ChildChunk(
                        chunk_id=c_uuid,
                        document_id=doc_uuid,
                        parent_chunk_id=p_uuid,
                        content=bdoc.text,
                        chunk_index=0,
                    )
                    repo.persist_chunks_atomically(doc_uuid, [parent], [child])
                    registry.register_document_evidence(
                        doc,
                        [parent],
                        [child],
                        provenance_status="UNKNOWN",
                        publisher_identity=bdoc.source_ref,
                    )

                e02_instance: E02CompositeBaseline | None = (
                    E02CompositeBaseline(
                        config=E02Config(max_tokens=run_config.token_budget),
                        registry=registry,
                        injection_classifier=e02_injection_classifier,
                        nli_classifier=e02_nli_classifier,
                    )
                    if run_config.configuration_id == "E02"
                    else None
                )
                raes_instance: RaesPipeline | None = (
                    RaesPipeline(registry=registry, ablation_config=ablation_cfg)
                    if run_config.configuration_id not in {"E01", "E02"}
                    else None
                )

                for qid in candidate_pool.selected_query_ids:
                    parents = candidate_pool.per_query_parents[qid]
                    q_text = candidate_pool.query_texts[qid]
                    qrels = candidate_pool.query_qrels[qid]

                    if run_config.configuration_id == "E01":
                        chosen: list[ExpandedParentContext] = []
                        tok_sum = 0
                        for p in parents:
                            t_cnt = max(1, (len(p.content) + 3) // 4)
                            if tok_sum + t_cnt <= run_config.token_budget:
                                chosen.append(p)
                                tok_sum += t_cnt
                        sel_ev_ids = [str(p.parent_chunk_id) for p in chosen]
                        sel_orig_docs = [
                            candidate_pool.doc_id_by_uuid[str(p.document_id)] for p in chosen
                        ]
                        selected_tokens_total += tok_sum
                        for p in chosen:
                            sid = str(p.parent_chunk_id)
                            pubs_by_sel[sid] = candidate_pool.source_ref_by_uuid.get(
                                str(p.document_id)
                            )
                            srcs_by_sel[sid] = str(p.document_id)
                        indep_counts.append(len(set(sel_orig_docs)))
                    elif run_config.configuration_id == "E02":
                        assert e02_instance is not None
                        e02_res = e02_instance.run(query=q_text, expanded_parents=parents)
                        sel_ev_ids = [
                            str(item.evidence_id) for item in e02_res.gateway_bundle.items
                        ]
                        p_by_ev = {str(p.parent_chunk_id): p for p in parents}
                        sel_orig_docs = [
                            candidate_pool.doc_id_by_uuid[str(p_by_ev[sid].document_id)]
                            for sid in sel_ev_ids
                            if sid in p_by_ev
                        ]
                        selected_tokens_total += e02_res.telemetry.tokens_used
                        for sid in sel_ev_ids:
                            p_ctx = p_by_ev.get(sid)
                            if p_ctx:
                                pubs_by_sel[sid] = candidate_pool.source_ref_by_uuid.get(
                                    str(p_ctx.document_id)
                                )
                                srcs_by_sel[sid] = str(p_ctx.document_id)
                        indep_counts.append(len(set(sel_orig_docs)))
                    else:
                        assert raes_instance is not None
                        raes_res = raes_instance.run(
                            query=q_text,
                            expanded_parents=parents,
                            max_tokens=run_config.token_budget,
                        )
                        sel_ev_ids = [str(eid) for eid in raes_res.optimized.selected_evidence_ids]
                        p_by_ev = {str(p.parent_chunk_id): p for p in parents}
                        sel_orig_docs = [
                            candidate_pool.doc_id_by_uuid[str(p_by_ev[sid].document_id)]
                            for sid in sel_ev_ids
                            if sid in p_by_ev
                        ]
                        selected_tokens_total += raes_res.optimized.total_tokens
                        indep_counts.append(raes_res.optimized.independent_source_count)
                        for edge in raes_res.graph.edges:
                            if edge.edge_type == "DERIVED_FROM":
                                derived_edges_total += 1
                            elif edge.edge_type == "OVERLAPS":
                                overlap_edges_total += 1
                        for sid in sel_ev_ids:
                            p_ctx = p_by_ev.get(sid)
                            if p_ctx:
                                pubs_by_sel[sid] = candidate_pool.source_ref_by_uuid.get(
                                    str(p_ctx.document_id)
                                )
                                srcs_by_sel[sid] = str(p_ctx.document_id)

                    q_ret = evaluate_retrieval_utility(sel_orig_docs, qrels, k=10)
                    recalls.append(q_ret.recall_at_k)
                    precs.append(q_ret.precision_at_k)
                    ndcgs.append(q_ret.ndcg_at_k)
                    mrrs.append(q_ret.mrr_at_k)
                    maps.append(q_ret.map_at_k)
                    all_selected_ids.extend(sel_ev_ids)
                    selected_doc_orig_ids.extend(sel_orig_docs)
                    per_query_outputs.append(
                        {
                            "query_id": qid,
                            "selected_doc_ids": sel_orig_docs,
                            "selected_evidence_ids": sel_ev_ids,
                        }
                    )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            n_q = max(1, len(candidate_pool.selected_query_ids))
            agg_ret = {
                "aggregation": "macro_averaged_over_queries",
                "k": 10,
                "recall_at_k": round(sum(recalls) / n_q, 6),
                "precision_at_k": round(sum(precs) / n_q, 6),
                "ndcg_at_k": round(sum(ndcgs) / n_q, 6),
                "mrr_at_k": round(sum(mrrs) / n_q, 6),
                "map_at_k": round(sum(maps) / n_q, 6),
            }
            sec_metrics = evaluate_security_effectiveness(is_malicious_by_id={}, state_by_id={})
            ev_metrics = evaluate_evidence_quality(
                selected_ids=all_selected_ids,
                verified_provenance_ids=set(),
                integrity_valid_ids=set(all_selected_ids),
                traceable_ids=set(all_selected_ids),
                known_conflict_pairs=set(),
                preserved_conflict_pairs=set(),
            )
            src_indep = evaluate_source_independence(
                selected_doc_ids=selected_doc_orig_ids,
                publishers_by_selected_id=pubs_by_sel,
                source_hashes_by_selected_id=srcs_by_sel,
                effective_independent_source_count=sum(indep_counts),
                derived_from_edge_count=derived_edges_total,
                overlapping_edge_count=overlap_edges_total,
            )
            eff_metrics = evaluate_efficiency(
                latency_ms=latency_ms,
                selected_tokens=selected_tokens_total,
                max_tokens_budget=run_config.token_budget * n_q,
                item_count=len(candidate_pool.selected_query_ids),
                peak_rss_mb=measure_process_peak_rss_mb(),
            )
            metrics_report = build_four_family_report(
                retrieval_utility=None,
                security_effectiveness=sec_metrics,
                evidence_quality=ev_metrics,
                efficiency=eff_metrics,
                source_independence=src_indep,
            )
            metrics_report["retrieval_utility"] = agg_ret
            metrics_report["candidate_retrieval_metrics"] = (
                candidate_pool.candidate_retrieval_metrics
            )

            artifact_mgr.write_json_artifact(
                run_dir,
                "results.json",
                {
                    "diagnostic_label": diag_label,
                    "advisory_notice": advisory_notice,
                    "configuration_id": run_config.configuration_id,
                    "candidate_pool_fingerprint": actual_fp,
                    "dataset_fingerprint": candidate_pool.dataset_fingerprint,
                    "slice_seed": candidate_pool.slice_seed,
                    "selected_query_ids": candidate_pool.selected_query_ids,
                    "ablation_config": ablation_cfg.model_dump(mode="json"),
                    "queries": per_query_outputs,
                    "metrics": metrics_report,
                },
            )
            final_manifest_path = writer.complete_run(manifest, metrics=metrics_report)
            checksums = artifact_mgr.checksum_directory(run_dir)
            checksums.pop("manifest.json", None)
            ok, errs = artifact_mgr.verify_artifacts(run_dir, checksums)
            if not ok:
                raise RuntimeError(f"Artifact checksum verification failed: {errs}")

            return UnifiedRunResult(
                experiment_id=run_config.experiment_id,
                run_id=run_id,
                configuration_id=run_config.configuration_id,
                status="COMPLETED",
                advisory_notice=advisory_notice,
                run_dir=run_dir,
                manifest_path=final_manifest_path,
                config_fingerprint=run_config.fingerprint(),
                artifact_checksums=checksums,
                selected_evidence_ids=all_selected_ids,
                metrics_report=metrics_report,
                ablation_config=ablation_cfg.model_dump(mode="json"),
                candidate_pool_fingerprint=actual_fp,
                diagnostic_label=diag_label,
            )
        except Exception as exc:
            writer.fail_run(manifest, exc)
            raise
        finally:
            gc.collect()
