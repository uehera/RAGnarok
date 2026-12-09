"""
Query Retrieval & Context Assembly Pipeline Coordinator.

Integrates:
1. Lexical (BM25s), Dense (TurboVec), or Hybrid (RRF) Retrieval
2. Cross-Encoder Reranking
3. Parent Context Expansion and Rank-Ordered Token Budgeting
"""

from __future__ import annotations

import os
import threading
import time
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


def _load_cached_lexical(path: Path, config: Any) -> LexicalIndex:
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


def _load_cached_dense(path: Path, config: Any) -> DenseIndex:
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


def extract_document_filter(
    query: str,
    repo: RelationalRepository | None,
    all_docs: list[Any] | None = None,
) -> str | None:
    """
    Extracts a target document filter if the query explicitly references
    a document filename or stem present in the repository.
    """
    if not repo and all_docs is None:
        return None
    try:
        docs = (
            all_docs
            if all_docs is not None
            else (repo.list_all_documents() if repo and hasattr(repo, "list_all_documents") else [])
        )
        query_lower = query.lower()
        for doc in docs:
            fn = doc.filename.lower()
            if fn in query_lower:
                return doc.filename
            stem = fn.rsplit(".", 1)[0]
            if len(stem) > 4 and stem in query_lower:
                return doc.filename
    except Exception as exc:
        logger.debug("Failed to extract doc_filter from query", error=str(exc))
    return None


def retrieve_and_assemble_context(
    query: str,
    config: AppConfig,
    strategy: str = "hybrid",
    rerank: bool = True,
    budget: int = 0,
    doc_filter: str | None = None,
    multi_hop: bool | None = None,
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

    cached_docs: list[Any] | None = None
    if doc_filter is None and repo:
        cached_docs = repo.list_all_documents() if hasattr(repo, "list_all_documents") else []
        doc_filter = extract_document_filter(query, repo, all_docs=cached_docs)
        if doc_filter:
            logger.info("Auto-detected target document filter from query", doc_filter=doc_filter)

    bm25_path = Path(resolve_repo_path("data/indexes/bm25"))
    dense_path = Path(resolve_repo_path("data/indexes/dense"))

    candidates: list[ChildResultCandidate] = []
    top_n = config.reranking.top_n if rerank else config.reranking.top_k
    search_k = max(top_n * 5, 100) if doc_filter else top_n

    has_bm25 = bm25_path.exists() and any(f.name != ".gitkeep" for f in bm25_path.iterdir())
    has_dense = dense_path.exists() and any(f.name != ".gitkeep" for f in dense_path.iterdir())

    lex_searcher: LexicalSearcher | None = None
    if has_bm25:
        try:
            lex_idx = _load_cached_lexical(bm25_path, config=config.lexical_retrieval)
            lex_searcher = LexicalSearcher(
                index=lex_idx, repository=repo, config=config.lexical_retrieval
            )
        except Exception as exc:
            logger.warning("Failed to load BM25 index for retrieval", error=str(exc))

    dense_searcher: DenseSearcher | None = None
    if has_dense:
        try:
            dense_idx = _load_cached_dense(dense_path, config=config.dense_retrieval)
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

    # Filter candidates by document scope if active
    if doc_filter and repo:
        doc_pattern = doc_filter.strip().lower()
        all_docs = (
            cached_docs
            if cached_docs is not None
            else (repo.list_all_documents() if hasattr(repo, "list_all_documents") else [])
        )
        matching_doc_ids = {
            d.document_id
            for d in all_docs
            if doc_pattern in d.filename.lower() or d.filename.lower() in doc_pattern
        }
        if matching_doc_ids:
            candidates = [c for c in candidates if c.document_id in matching_doc_ids]
        else:
            # Fallback exact lookup
            exact_doc = repo.get_document_by_filename(doc_filter)
            if exact_doc:
                matching_doc_ids = {exact_doc.document_id}
                candidates = [c for c in candidates if c.document_id == exact_doc.document_id]
            else:
                candidates = []

        # Fallback: if post-RRF filtering returned fewer than top_k chunks for a targeted doc,
        # pull child chunks directly from matching_doc_ids so target-doc queries never miss.
        if matching_doc_ids and len(candidates) < config.reranking.top_k and hasattr(repo, "get_child_chunks"):
            seen_ids = {c.chunk_id for c in candidates}
            for target_doc_id in matching_doc_ids:
                for ch in repo.get_child_chunks(target_doc_id):
                    if ch.chunk_id not in seen_ids:
                        seen_ids.add(ch.chunk_id)
                        candidates.append(
                            ChildResultCandidate(
                                chunk_id=ch.chunk_id,
                                document_id=ch.document_id,
                                parent_chunk_id=ch.parent_chunk_id,
                                text=ch.content,
                                score=0.01,
                                rank=len(candidates) + 1,
                                source="doc_filter_fallback",
                            )
                        )
        candidates = candidates[:top_n]

    # 2. Cross-Encoder Reranking Stage
    start_rerank = time.perf_counter()
    if rerank and candidates and config.reranking.enabled:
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
    )

    if config.raes.enabled and candidates and repo is not None:
        try:
            from ragnarok.evidence import EvidenceRegistry
            from ragnarok.optimizer import OptimizerConfig
            from ragnarok.policy import EligibilityPolicyConfig
            from ragnarok.raes import RaesPipeline

            expanded_parents = ctx_service.expander.expand(candidates, target_doc=doc_filter)
            screening_result = None
            if ctx_service.context_guard is not None:
                expanded_parents, screening_result = ctx_service.context_guard.screen_parents(
                    expanded_parents
                )

            registry = EvidenceRegistry(repo.pool)
            registry.ensure_schema()

            from ragnarok.core.model_registry import get_raes_model_registry

            model_reg = (
                get_raes_model_registry()
                if (
                    not config.raes.models.dev_disable_models
                    and (config.raes.models.j10.enabled or config.raes.models.c09.enabled)
                )
                else None
            )
            raes = RaesPipeline(
                registry=registry,
                policy=None,
                optimizer=None,
                model_config=config.raes.models,
                model_registry=model_reg,
            )
            raes.policy.config = EligibilityPolicyConfig(
                security_mode=config.raes.security_mode,
                max_pra_risk=config.raes.max_pra_risk,
                max_ira_risk=config.raes.max_ira_risk,
                max_inra_risk=config.raes.max_inra_risk,
                escalate_uncertainty_threshold=config.raes.escalate_uncertainty_threshold,
            )
            raes.optimizer.config = OptimizerConfig(
                max_tokens=ctx_config.max_tokens,
                min_claim_coverage=config.raes.min_claim_coverage,
                preserve_conflicts=config.raes.preserve_conflicts,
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
            payload.raes_telemetry = build_raes_telemetry_from_result(config, raes_res)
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
            payload = ctx_service.build_context(candidates, target_doc=doc_filter)
            payload.gateway_bundle = None
            payload.raes_telemetry = build_fallback_telemetry(
                config,
                failure_code=getattr(raes_exc, "code", type(raes_exc).__name__),
            )
            timings["context_ms"] = (time.perf_counter() - start_ctx) * 1000.0
            return payload, candidates, timings

    from ragnarok.core.telemetry import build_non_raes_telemetry

    payload = ctx_service.build_context(candidates, target_doc=doc_filter)
    payload.gateway_bundle = None
    payload.raes_telemetry = None if config.raes.enabled else build_non_raes_telemetry(config)
    timings["context_ms"] = (time.perf_counter() - start_ctx) * 1000.0

    return payload, candidates, timings
