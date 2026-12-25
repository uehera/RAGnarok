"""
Query Retrieval & Context Assembly Pipeline Coordinator.

Integrates:
1. Lexical (BM25s), Dense (TurboVec), or Hybrid (RRF) Retrieval
2. Cross-Encoder Reranking
3. Parent Context Expansion and Rank-Ordered Token Budgeting
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import structlog

from ragnarok.context.contract import AssembledContextPayload
from ragnarok.context.service import ContextManagementService
from ragnarok.core.config import AppConfig, resolve_repo_path
from ragnarok.indexing.dense import DenseIndex
from ragnarok.indexing.lexical import LexicalIndex
from ragnarok.retrieval.contract import ChildResultCandidate
from ragnarok.retrieval.dense_search import DenseSearcher
from ragnarok.retrieval.fusion import HybridFusionService
from ragnarok.retrieval.lexical_search import LexicalSearcher
from ragnarok.retrieval.multihop import run_multihop_search
from ragnarok.retrieval.reranker import (
    FlashRankCrossEncoder,
    SentenceTransformerCrossEncoder,
    rerank_candidates,
)
from ragnarok.storage.database import get_db_pool
from ragnarok.storage.repository import RelationalRepository

logger = structlog.get_logger(__name__)

_INDEX_CACHE: dict[tuple[str, str, int], Any] = {}
_INDEX_CACHE_LOCK = threading.Lock()


def clear_index_cache() -> None:
    """Clear cached lexical and dense retrieval index instances."""
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE.clear()


def _dir_signature(path: Path) -> int | None:
    try:
        root_mtime = path.stat().st_mtime_ns
        if not isinstance(root_mtime, int):
            return None
        mtimes = [root_mtime]
        for child in path.iterdir():
            if getattr(child, "name", None) != ".gitkeep":
                child_mtime = child.stat().st_mtime_ns
                if not isinstance(child_mtime, int):
                    return None
                mtimes.append(child_mtime)
        return max(mtimes)
    except OSError:
        return None


def _load_cached_lexical(path: Path, config: Any, backend: str = "legacy") -> Any:
    if backend == "tantivy_usearch":
        from ragnarok.indexing.tantivy_lexical import TantivyLexicalIndex

        sig = _dir_signature(path)
        resolved = str(path.resolve())
        key = ("tantivy", resolved, sig or 0)
        with _INDEX_CACHE_LOCK:
            idx = _INDEX_CACHE.get(key)
            if idx is None:
                for k in [k for k in _INDEX_CACHE if k[0] == "tantivy" and k[1] == resolved]:
                    del _INDEX_CACHE[k]
                idx = TantivyLexicalIndex.load(path)
                _INDEX_CACHE[key] = idx
            return idx

    sig = _dir_signature(path)
    if sig is None:
        return LexicalIndex.load(path, config=config)
    resolved = str(path.resolve())
    key = ("lexical", resolved, sig)
    with _INDEX_CACHE_LOCK:
        idx = _INDEX_CACHE.get(key)
        if idx is None:
            for k in [k for k in _INDEX_CACHE if k[0] == "lexical" and k[1] == resolved]:
                del _INDEX_CACHE[k]
            idx = LexicalIndex.load(path, config=config)
            _INDEX_CACHE[key] = idx
        return idx


def _load_cached_dense(
    path: Path, config: Any, backend: str = "legacy", dtype: str = "i8"
) -> Any:
    if backend == "tantivy_usearch":
        from ragnarok.indexing.usearch_dense import USearchDenseIndex

        sig = _dir_signature(path.parent)
        resolved = str(path.resolve())
        key = ("usearch", resolved, sig or 0)
        with _INDEX_CACHE_LOCK:
            idx = _INDEX_CACHE.get(key)
            if idx is None:
                for k in [k for k in _INDEX_CACHE if k[0] == "usearch" and k[1] == resolved]:
                    del _INDEX_CACHE[k]
                idx = USearchDenseIndex.load(
                    path,
                    config=config,
                    dtype=dtype if dtype in ("i8", "f16", "f32") else "i8",
                )
                _INDEX_CACHE[key] = idx
            return idx

    sig = _dir_signature(path)
    if sig is None:
        return DenseIndex.load(path, config=config)
    resolved = str(path.resolve())
    key = ("dense", resolved, sig)
    with _INDEX_CACHE_LOCK:
        idx = _INDEX_CACHE.get(key)
        if idx is None:
            for k in [k for k in _INDEX_CACHE if k[0] == "dense" and k[1] == resolved]:
                del _INDEX_CACHE[k]
            idx = DenseIndex.load(path, config=config)
            _INDEX_CACHE[key] = idx
        return idx


def extract_document_filters(
    query: str,
    repo: RelationalRepository | None,
    all_docs: list[Any] | None = None,
) -> list[str]:
    """
    Extracts all target document filenames explicitly referenced in the query.
    Supports multi-document queries (e.g., comparing fileA.csv and fileB.json).
    """
    if not repo and all_docs is None:
        return []
    matched: list[str] = []
    try:
        docs = (
            all_docs
            if all_docs is not None
            else (repo.list_all_documents() if repo and hasattr(repo, "list_all_documents") else [])
        )
        query_lower = query.lower()
        for doc in docs:
            fn = doc.filename.lower()
            stem = fn.rsplit(".", 1)[0]
            if (
                fn in query_lower or (len(stem) > 4 and stem in query_lower)
            ) and doc.filename not in matched:
                matched.append(doc.filename)
    except Exception as exc:
        logger.debug("Failed to extract doc_filters from query", error=str(exc))
    return matched


def extract_document_filter(
    query: str,
    repo: RelationalRepository | None,
    all_docs: list[Any] | None = None,
) -> str | None:
    """Backward-compatible single-document filter extractor."""
    matches = extract_document_filters(query, repo, all_docs=all_docs)
    return matches[0] if matches else None


def _apply_per_doc_diversity(
    candidates: list[ChildResultCandidate],
    max_per_doc: int,
    top_k: int,
) -> list[ChildResultCandidate]:
    """Ensure diverse multi-document representation while backfilling up to top_k."""
    if not candidates or max_per_doc <= 0:
        return candidates[:top_k]
    selected: list[ChildResultCandidate] = []
    overflow: list[ChildResultCandidate] = []
    counts: dict[Any, int] = {}
    for cand in candidates:
        cnt = counts.get(cand.document_id, 0)
        if cnt < max_per_doc:
            selected.append(cand)
            counts[cand.document_id] = cnt + 1
        else:
            overflow.append(cand)
    if len(selected) < top_k and overflow:
        selected.extend(overflow[: top_k - len(selected)])
    return selected[:top_k]


def retrieve_and_assemble_context(
    query: str,
    config: AppConfig,
    strategy: str = "hybrid",
    rerank: bool = True,
    budget: int = 0,
    doc_filter: str | list[str] | None = None,
    multi_hop: bool | None = None,
    status_callback: Callable[[str], None] | None = None,
) -> tuple[AssembledContextPayload, list[ChildResultCandidate], dict[str, float]]:
    """
    Executes end-to-end retrieval, reranking, parent expansion, and budgeting:
    1. Loads BM25s and TurboVec indexes from data/indexes/.
    2. Runs Lexical, Dense, or Hybrid (RRF) search.
    3. Re-scores candidates using Cross-Encoder (if enabled).
    4. Expands parent chunks from DuckDB and applies token budgeting.

    Parameters:
        query: User input retrieval query.
        config: Application configuration.
        strategy: Retrieval strategy ("hybrid", "dense", "lexical").
        rerank: Whether to execute Cross-Encoder reranking.
        budget: Token budget override (0 uses config default).
        doc_filter: Optional filename filter to restrict retrieval to a specific document.

    Returns:
        tuple[AssembledContextPayload, list[ChildResultCandidate], dict[str, float]]:
            (assembled_payload, ranked_candidates, stage_latencies)
    """
    timings: dict[str, float] = {
        "retrieval_ms": 0.0,
        "rerank_ms": 0.0,
        "context_ms": 0.0,
    }

    repo: RelationalRepository | None = None
    try:
        db_url = os.getenv("DATABASE_URL", config.secrets.database_url)
        pool = get_db_pool(db_url)
        repo = RelationalRepository(pool)
    except Exception as exc:
        from ragnarok.core.config import RaesSecurityMode
        from ragnarok.core.exceptions import RaesUnavailableError
        from ragnarok.core.telemetry import build_fallback_telemetry, build_non_raes_telemetry

        logger.warning("Database unavailable for retrieval pipeline", error_type=type(exc).__name__)
        if not config.raes.enabled:
            telemetry = build_non_raes_telemetry(config)
        elif (
            config.raes.allow_fallback_on_error
            and config.raes.security_mode == RaesSecurityMode.NORMAL
        ):
            telemetry = build_fallback_telemetry(config, failure_code="RAES_UNAVAILABLE")
        else:
            raise RaesUnavailableError(
                "Retrieval database pool unavailable for RAES enforcement.",
                context={
                    "component": "DatabasePool",
                    "security_mode": config.raes.security_mode.value,
                    "error_type": type(exc).__name__,
                },
            ) from exc

        return (
            AssembledContextPayload(
                total_tokens=0,
                max_tokens_budget=budget if budget > 0 else config.context_management.max_tokens,
                selected_parent_count=0,
                omitted_parent_count=0,
                assembled_context_text="",
                provenance_map={},
                gateway_bundle=None,
                raes_telemetry=telemetry,
            ),
            [],
            timings,
        )

    # 1. Retrieval Stage
    start_retrieval = time.perf_counter()
    if status_callback is not None:
        with contextlib.suppress(Exception):
            status_callback("Searching indexes (BM25 + Vector)...")

    cached_docs: list[Any] | None = None
    if doc_filter is None and repo:
        cached_docs = repo.list_all_documents() if hasattr(repo, "list_all_documents") else []
        detected_filters = extract_document_filters(query, repo, all_docs=cached_docs)
        if detected_filters:
            doc_filter = detected_filters if len(detected_filters) > 1 else detected_filters[0]
            logger.info("Auto-detected target document filter(s) from query", doc_filter=doc_filter)

    bm25_path = Path(resolve_repo_path("data/indexes/bm25"))
    dense_path = Path(resolve_repo_path("data/indexes/dense"))

    candidates: list[ChildResultCandidate] = []
    top_n = config.reranking.top_n if rerank else config.reranking.top_k
    search_k = max(top_n * 5, 100) if doc_filter else top_n

    backend = "legacy" if config.raes.enabled else config.indexing.backend
    if backend == "tantivy_usearch":
        tantivy_path = Path(resolve_repo_path(config.indexing.tantivy_dir))
        usearch_file = Path(resolve_repo_path(config.indexing.usearch_path))
        has_tantivy = (tantivy_path / "meta.json").exists()
        has_usearch = usearch_file.exists() and usearch_file.with_suffix(".keymap.json").exists()
        if not has_tantivy and not has_usearch and bm25_path.exists() and dense_path.exists():
            # Fallback to legacy BM25s + TurboVec when only legacy artifacts are present (e.g. research/test fixtures)
            backend = "legacy"
            tantivy_path = bm25_path
            usearch_file = dense_path
            has_bm25 = any(f.name != ".gitkeep" for f in bm25_path.iterdir())
            has_dense = any(f.name != ".gitkeep" for f in dense_path.iterdir())
        else:
            has_bm25 = has_tantivy
            has_dense = has_usearch
    else:
        tantivy_path = bm25_path
        usearch_file = dense_path
        has_bm25 = bm25_path.exists() and any(f.name != ".gitkeep" for f in bm25_path.iterdir())
        has_dense = dense_path.exists() and any(f.name != ".gitkeep" for f in dense_path.iterdir())

    lex_searcher: LexicalSearcher | None = None
    if has_bm25:
        try:
            lex_idx = _load_cached_lexical(
                tantivy_path if backend == "tantivy_usearch" else bm25_path,
                config=config.lexical_retrieval,
                backend=backend,
            )
            lex_searcher = LexicalSearcher(
                index=lex_idx, repository=repo, config=config.lexical_retrieval
            )
        except Exception as exc:
            logger.warning("Failed to load lexical index for retrieval", error=str(exc))

    dense_searcher: DenseSearcher | None = None
    if has_dense:
        try:
            dense_idx = _load_cached_dense(
                usearch_file if backend == "tantivy_usearch" else dense_path,
                config=config.dense_retrieval,
                backend=backend,
                dtype=config.indexing.usearch_dtype,
            )
            dense_searcher = DenseSearcher(
                index=dense_idx, repository=repo, config=config.dense_retrieval
            )
        except Exception as exc:
            logger.warning("Failed to load dense index for retrieval", error=str(exc))

    use_multi_hop = config.hybrid_retrieval.enable_multi_hop if multi_hop is None else multi_hop
    search_fn = None
    if strategy == "hybrid" and lex_searcher and dense_searcher:
        fusion_svc = HybridFusionService(
            lexical_searcher=lex_searcher,
            dense_searcher=dense_searcher,
            config=config.hybrid_retrieval,
        )
        search_fn = lambda q, k: fusion_svc.search(query=q, top_k=k)  # noqa: E731
    elif strategy == "dense" and dense_searcher:
        search_fn = lambda q, k: dense_searcher.search(query=q, top_k=k)  # noqa: E731
    elif strategy in ("bm25", "lexical") and lex_searcher:
        search_fn = lambda q, k: lex_searcher.search(query=q, top_k=k)  # noqa: E731
    elif lex_searcher:
        logger.warning(
            "Requested retrieval strategy unavailable; degrading to lexical search",
            requested_strategy=strategy,
        )
        search_fn = lambda q, k: lex_searcher.search(query=q, top_k=k)  # noqa: E731
    elif dense_searcher:
        logger.warning(
            "Requested retrieval strategy unavailable; degrading to dense search",
            requested_strategy=strategy,
        )
        search_fn = lambda q, k: dense_searcher.search(query=q, top_k=k)  # noqa: E731

    if search_fn is not None:
        if use_multi_hop:
            candidates = run_multihop_search(
                query=query,
                search_fn=search_fn,
                per_hop_k=search_k,
                final_top_k=search_k,
                max_per_doc=config.hybrid_retrieval.multi_hop_max_per_doc,
                rrf_k=config.hybrid_retrieval.k,
            )
        else:
            candidates = search_fn(query, search_k)

    timings["retrieval_ms"] = (time.perf_counter() - start_retrieval) * 1000.0

    # Filter candidates by document scope if active (supports single str or list[str])
    filter_patterns: list[str] = (
        [p.strip().lower() for p in doc_filter if p and p.strip()]
        if isinstance(doc_filter, list)
        else ([doc_filter.strip().lower()] if isinstance(doc_filter, str) and doc_filter.strip() else [])
    )
    if filter_patterns and repo:
        all_docs = (
            cached_docs
            if cached_docs is not None
            else (repo.list_all_documents() if hasattr(repo, "list_all_documents") else [])
        )
        matching_doc_ids = {
            d.document_id
            for d in all_docs
            if any(pat in d.filename.lower() or d.filename.lower() in pat for pat in filter_patterns)
        }
        if matching_doc_ids:
            candidates = [c for c in candidates if c.document_id in matching_doc_ids]
        else:
            # Fallback exact lookup
            exact_ids = set()
            for pat in filter_patterns:
                exact_doc = repo.get_document_by_filename(pat)
                if exact_doc:
                    exact_ids.add(exact_doc.document_id)
            matching_doc_ids = exact_ids
            candidates = [c for c in candidates if c.document_id in matching_doc_ids] if matching_doc_ids else []

        # Ensure every targeted document has at least one candidate chunk represented
        if matching_doc_ids and hasattr(repo, "get_child_chunks"):
            present_doc_ids = {c.document_id for c in candidates}
            seen_ids = {c.chunk_id for c in candidates}
            missing_doc_ids = [did for did in matching_doc_ids if did not in present_doc_ids]
            target_fill_ids = list(matching_doc_ids) if len(candidates) < config.reranking.top_k else missing_doc_ids
            for target_doc_id in target_fill_ids:
                for ch in repo.get_child_chunks(target_doc_id):
                    if ch.chunk_id not in seen_ids:
                        seen_ids.add(ch.chunk_id)
                        candidates.append(
                            ChildResultCandidate(
                                chunk_id=ch.chunk_id,
                                document_id=ch.document_id,
                                parent_chunk_id=ch.parent_chunk_id,
                                content=ch.content,
                                fusion_score=0.01,
                                fusion_rank=len(candidates) + 1,
                            )
                        )
                        if len(candidates) >= top_n and target_doc_id in missing_doc_ids:
                            break
        candidates = candidates[:top_n]

    # 2. Cross-Encoder Reranking Stage
    start_rerank = time.perf_counter()
    if rerank and candidates and config.reranking.enabled:
        if status_callback is not None:
            with contextlib.suppress(Exception):
                status_callback("Reranking candidates...")
        try:
            reranker_cls = (
                FlashRankCrossEncoder
                if SentenceTransformerCrossEncoder is FlashRankCrossEncoder
                else SentenceTransformerCrossEncoder
            )
            reranker_model = reranker_cls(model_name=config.reranking.model)
            candidates = rerank_candidates(
                query=query,
                candidates=candidates,
                model=reranker_model,
                top_n=config.reranking.top_n,
                top_k=config.reranking.top_k,
                repository=repo,
            )
        except Exception as exc:
            logger.warning("Reranking failed; proceeding with retrieval order", error=str(exc))
    else:
        candidates = candidates[: config.reranking.top_k]

    if len(filter_patterns) != 1:
        candidates = _apply_per_doc_diversity(
            candidates,
            max_per_doc=max(2, config.hybrid_retrieval.multi_hop_max_per_doc),
            top_k=config.reranking.top_k,
        )

    ctx_target_doc: str | None = (
        doc_filter
        if isinstance(doc_filter, str)
        else (doc_filter[0] if isinstance(doc_filter, list) and len(doc_filter) == 1 else None)
    )

    timings["rerank_ms"] = (time.perf_counter() - start_rerank) * 1000.0

    # 3. Parent Context Expansion & Budgeting Stage
    start_ctx = time.perf_counter()
    ctx_config = config.context_management.model_copy()
    if budget > 0:
        ctx_config.max_tokens = budget

    ctx_service = ContextManagementService.from_config(
        parent_lookup=repo,
        config=ctx_config,
        guardrails_config=config.guardrails,
        optimize_context=not config.raes.enabled,
    )

    if config.raes.enabled and candidates and repo is not None:
        if status_callback is not None:
            with contextlib.suppress(Exception):
                status_callback("RAES-OPT screening & evidence authorization...")
        try:
            from ragnarok.evidence import EvidenceRegistry
            from ragnarok.raes.raes_opt_config import (
                build_raes_opt_pipeline,
                get_shared_raes_opt_components,
            )

            expanded_parents = ctx_service.expander.expand(candidates, target_doc=ctx_target_doc)
            screening_result = None
            if ctx_service.context_guard is not None:
                expanded_parents, screening_result = ctx_service.context_guard.screen_parents(
                    expanded_parents
                )

            registry = EvidenceRegistry(repo.pool)
            registry.ensure_schema()

            comp = get_shared_raes_opt_components(local_files_only=True)
            from ragnarok.core.config import RaesSecurityMode

            if (
                os.environ.get("RAGNAROK_FORBID_PROD_DB") != "1"
                and (
                    getattr(config.raes, "cra_backend", "local") == "online_llm"
                    or not getattr(config.raes, "ira_sentence_split", True)
                )
                and config.raes.security_mode == RaesSecurityMode.NORMAL
            ):
                from ragnarok.features.extractors import FeatureExtractionPipeline
                from ragnarok.guardrails.online_nli import OnlineLLMNLIClassifier

                base_fp = comp["feature_pipeline"]
                nli_clf = (
                    OnlineLLMNLIClassifier(
                        model_name=config.generation.model,
                        timeout_seconds=config.generation.timeout_seconds,
                    )
                    if getattr(config.raes, "cra_backend", "local") == "online_llm"
                    else base_fp.nli_classifier
                )
                interactive_fp = FeatureExtractionPipeline(
                    injection_classifier=base_fp.injection_classifier,
                    nli_classifier=nli_clf,
                    j10_calibration_profile=base_fp.j10_calibration_profile,
                    enable_sentence_split=bool(getattr(config.raes, "ira_sentence_split", True)),
                )
                interactive_fp._injection_score_cache = base_fp._injection_score_cache
                comp = {**comp, "feature_pipeline": interactive_fp}

            raes = build_raes_opt_pipeline(
                registry=registry,
                components=comp,
                security_mode=config.raes.security_mode,
            )
            raes_res = raes.run(
                query=query,
                expanded_parents=expanded_parents,
                max_tokens=ctx_config.max_tokens,
            )
            from ragnarok.core.telemetry import (
                build_raes_telemetry_from_result,
            )

            payload = raes_res.gateway_bundle.context_payload
            if screening_result is not None:
                payload.screened_threats = list(screening_result.threats_detected)
                payload.dropped_parents_count = screening_result.dropped_candidates
            payload.gateway_bundle = raes_res.gateway_bundle
            telemetry = build_raes_telemetry_from_result(config, raes_res)
            if isinstance(telemetry, dict):
                telemetry["raes_opt_active"] = True
                if isinstance(comp, dict):
                    spec_dict = comp.get("spec")
                    if isinstance(spec_dict, dict):
                        telemetry["raes_opt_config_sha256"] = spec_dict.get("config_sha256")
            payload.raes_telemetry = telemetry
            timings["context_ms"] = (time.perf_counter() - start_ctx) * 1000.0
            return payload, candidates, timings
        except Exception as raes_exc:
            from ragnarok.core.config import RaesSecurityMode
            from ragnarok.core.exceptions import RaesEnforcementError, RaesFallbackBlockedError
            from ragnarok.core.telemetry import build_fallback_telemetry

            if (
                not config.raes.allow_fallback_on_error
                or config.raes.security_mode != RaesSecurityMode.NORMAL
            ):
                if isinstance(raes_exc, RaesEnforcementError):
                    raise
                raise RaesFallbackBlockedError(
                    "RAES execution failed and fallback is disallowed.",
                    context={
                        "security_mode": config.raes.security_mode.value,
                        "error_type": type(raes_exc).__name__,
                    },
                ) from raes_exc

            logger.warning(
                "RAES pipeline failed; executing explicit unverified fallback",
                error_type=type(raes_exc).__name__,
            )
            payload = ctx_service.build_context(candidates, target_doc=ctx_target_doc)
            payload.gateway_bundle = None
            payload.raes_telemetry = build_fallback_telemetry(
                config,
                failure_code=getattr(raes_exc, "code", type(raes_exc).__name__),
            )
            timings["context_ms"] = (time.perf_counter() - start_ctx) * 1000.0
            return payload, candidates, timings

    from ragnarok.core.telemetry import build_non_raes_telemetry

    payload = ctx_service.build_context(candidates, target_doc=ctx_target_doc)
    payload.gateway_bundle = None
    payload.raes_telemetry = None if config.raes.enabled else build_non_raes_telemetry(config)
    timings["context_ms"] = (time.perf_counter() - start_ctx) * 1000.0

    return payload, candidates, timings


_WARMUP_LOCK = threading.Lock()
_WARMUP_STATE: dict[str, Any] = {
    "started": False,
    "completed": False,
    "in_progress": False,
    "elapsed_ms": None,
}


def get_warmup_status() -> dict[str, Any]:
    """Return a snapshot of the background model warmup status."""
    with _WARMUP_LOCK:
        return dict(_WARMUP_STATE)


def warmup_runtime_models(
    config: AppConfig | None = None,
    *,
    include_raes: bool = True,
) -> dict[str, Any]:
    """Eagerly warm local retrieval, reranking, index, and RAES-OPT models in memory."""
    from ragnarok.core.config import load_config
    from ragnarok.indexing.dense import FastEmbedEmbedder

    t0 = time.perf_counter()
    cfg = config if config is not None else load_config()
    warmed: dict[str, bool] = {
        "embedder": False,
        "reranker": False,
        "bm25_index": False,
        "dense_index": False,
        "raes_opt": False,
    }

    try:
        FastEmbedEmbedder(model_name=cfg.dense_retrieval.model).embed_texts(["warmup"])
        warmed["embedder"] = True
    except Exception:
        pass

    if cfg.reranking.enabled:
        try:
            reranker_cls = (
                FlashRankCrossEncoder
                if SentenceTransformerCrossEncoder is FlashRankCrossEncoder
                else SentenceTransformerCrossEncoder
            )
            reranker_cls(model_name=cfg.reranking.model).predict([("warmup", "warmup")])
            warmed["reranker"] = True
        except Exception:
            pass

    bm25_path = Path(resolve_repo_path("data/indexes/bm25"))
    if bm25_path.exists() and any(f.name != ".gitkeep" for f in bm25_path.iterdir()):
        try:
            _load_cached_lexical(bm25_path, config=cfg.lexical_retrieval)
            warmed["bm25_index"] = True
        except Exception:
            pass

    dense_path = Path(resolve_repo_path("data/indexes/dense"))
    if dense_path.exists() and any(f.name != ".gitkeep" for f in dense_path.iterdir()):
        try:
            _load_cached_dense(dense_path, config=cfg.dense_retrieval)
            warmed["dense_index"] = True
        except Exception:
            pass

    if include_raes and cfg.raes.enabled:
        try:
            from ragnarok.raes.raes_opt_config import get_shared_raes_opt_components

            comp = get_shared_raes_opt_components(local_files_only=True)
            fp = comp.get("feature_pipeline")
            ira = getattr(fp, "injection_classifier", None)
            if ira is not None and hasattr(ira, "predict_injection_score"):
                ira.predict_injection_score("warmup")
            if getattr(cfg.raes, "cra_backend", "local") != "online_llm":
                nli = getattr(fp, "nli_classifier", None)
                if nli is not None and hasattr(nli, "predict_grounding_batch"):
                    nli.predict_grounding_batch([("warmup context", "warmup claim")])
            warmed["raes_opt"] = True
        except Exception:
            pass

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    with _WARMUP_LOCK:
        _WARMUP_STATE["completed"] = True
        _WARMUP_STATE["in_progress"] = False
        _WARMUP_STATE["elapsed_ms"] = elapsed_ms
    return {"elapsed_ms": elapsed_ms, "warmed": warmed}


def start_background_warmup(
    config: AppConfig | None = None,
    *,
    include_raes: bool = True,
) -> threading.Thread | None:
    """Start non-blocking daemon warmup once per process unless forbidden by test env."""
    if os.environ.get("RAGNAROK_FORBID_PROD_DB") == "1":
        return None
    with _WARMUP_LOCK:
        if _WARMUP_STATE["started"]:
            return None
        _WARMUP_STATE["started"] = True
        _WARMUP_STATE["in_progress"] = True

    def _run() -> None:
        try:
            warmup_runtime_models(config=config, include_raes=include_raes)
        except Exception:
            with _WARMUP_LOCK:
                _WARMUP_STATE["in_progress"] = False

    thread = threading.Thread(target=_run, daemon=True, name="ragnarok-model-warmup")
    thread.start()
    return thread
