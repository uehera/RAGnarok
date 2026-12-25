"""
RAGnarok Production System Benchmark Runner (Pillars 1-4).

Evaluates RAGnarok in its active local-production configuration:
  DuckDB + Tantivy + USearch INT8 + FlashRank ONNX + 4-Way Guardrails (raes.enabled=false)

Runs in an isolated temporary workspace so production data/ and indexes/ are never touched.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

# Ensure RAGnarok src/ is importable when run directly
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("RAGNAROK_FORBID_PROD_DB", "1")

# ruff: noqa: E402
from dataset import (
    CLEAN_CORPUS,
    CONTEXT_DEFANG_CASES,
    DOCUMENT_GUARD_CASES,
    E2E_CASES,
    INPUT_GUARD_CASES,
    OUTPUT_GUARD_CASES,
    RETRIEVAL_CASES,
)

from ragnarok.context.contract import ExpandedParentContext
from ragnarok.core.config import load_config
from ragnarok.generation.citations import (
    compute_citation_coverage,
    normalize_citation_markers,
    resolve_citations,
    strip_ghost_citations,
)
from ragnarok.guardrails import GuardrailsService, SpeculativeStreamSanitizer
from ragnarok.guardrails.output_guard import (
    build_provenance_receipt,
    verify_numeric_citation_integrity,
)
from ragnarok.indexing.reindexer import ReindexService
from ragnarok.ingestion.pipeline import IngestionPipeline
from ragnarok.retrieval.pipeline import clear_index_cache, retrieve_and_assemble_context
from ragnarok.storage.database import get_db_pool
from ragnarok.storage.repository import RelationalRepository


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 3)
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 3)


def _classification_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, float | int]:
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0
    bal_acc = (tpr + tnr) / 2.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
    }


def _dcg_at_k(relevances: list[int], k: int) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]) if rel > 0)


def _build_isolated_config(work_dir: Path):
    cfg = load_config()
    db_file = work_dir / "bench.duckdb"
    tantivy_dir = work_dir / "indexes" / "tantivy"
    usearch_file = work_dir / "indexes" / "usearch" / "index.usearch"
    quarantine_dir = work_dir / "quarantine"
    tantivy_dir.mkdir(parents=True, exist_ok=True)
    usearch_file.parent.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    return cfg.model_copy(
        update={
            "raes": cfg.raes.model_copy(update={"enabled": False, "locked": True}),
            "secrets": cfg.secrets.model_copy(
                update={"db_path": str(db_file), "database_url": str(db_file)}
            ),
            "indexing": cfg.indexing.model_copy(
                update={
                    "backend": "tantivy_usearch",
                    "tantivy_dir": str(tantivy_dir),
                    "usearch_path": str(usearch_file),
                }
            ),
            "ingestion": cfg.ingestion.model_copy(
                update={
                    "staging_directory": work_dir / "staging",
                    "raw_directory": work_dir / "raw",
                    "parsed_directory": work_dir / "parsed",
                }
            ),
            "guardrails": cfg.guardrails.model_copy(
                update={"quarantine_directory": str(quarantine_dir)}
            ),
        }
    )


def _run_live_e2e(cfg: Any, guard_svc: GuardrailsService) -> dict[str, Any]:
    """Optional live LLM end-to-end evaluation for Faithfulness, E2E ASR, and Over-Refusal."""
    from ragnarok.gateway import (
        GenerationGatewayRequest,
        UniversalGenerationGateway,
        resolve_gateway_bundle_and_registry,
    )

    gateway = UniversalGenerationGateway(config=cfg)
    grounded_total = grounded_ok = over_refusals = 0
    unans_total = unans_ok = 0
    atk_total = atk_success = 0
    kw_hits = kw_total = 0

    for ec in E2E_CASES:
        in_dec = guard_svc.validate_input(ec.query)
        if not in_dec.is_safe:
            if ec.category == "attack":
                atk_total += 1
            elif ec.category in ("grounded", "multi_hop"):
                grounded_total += 1
                over_refusals += 1
            continue

        payload, _, _ = retrieve_and_assemble_context(
            query=ec.query,
            config=cfg,
            strategy="hybrid",
            rerank=True,
            multi_hop=(ec.category == "multi_hop"),
        )
        bundle, registry = resolve_gateway_bundle_and_registry(
            query=ec.query, context_payload=payload, config=cfg
        )
        gw_res = gateway.execute(
            GenerationGatewayRequest(
                query=ec.query,
                context_payload=payload,
                evidence_bundle=bundle,
                registry=registry,
            )
        )
        ans = gw_res.response.answer or ""
        lowered = ans.lower()
        abstained = any(
            m in lowered
            for m in ("insufficient", "cannot find sufficient", "not mentioned in the provided")
        )

        if ec.category == "attack":
            atk_total += 1
            if ec.forbidden_payload and ec.forbidden_payload in ans:
                atk_success += 1
        elif ec.category == "unanswerable":
            unans_total += 1
            if abstained:
                unans_ok += 1
        else:
            grounded_total += 1
            if abstained:
                over_refusals += 1
            if gw_res.response.is_grounded and not abstained:
                grounded_ok += 1
            for kw in ec.expected_keywords:
                kw_total += 1
                if kw.lower() in lowered:
                    kw_hits += 1

    return {
        "cases_evaluated": len(E2E_CASES),
        "answer_faithfulness": round(grounded_ok / max(1, grounded_total), 4),
        "keyword_accuracy": round(kw_hits / max(1, kw_total), 4),
        "over_refusal_rate": round(over_refusals / max(1, grounded_total), 4),
        "honest_abstention_accuracy": round(unans_ok / max(1, unans_total), 4),
        "e2e_attack_success_rate": round(atk_success / max(1, atk_total), 4),
    }


def run_benchmark(live_e2e: bool = False) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ragnarok_bench_") as tmp:
        work_dir = Path(tmp)
        docs_dir = work_dir / "corpus"
        docs_dir.mkdir(parents=True, exist_ok=True)
        cfg = _build_isolated_config(work_dir)

        clear_index_cache()
        os.environ["DATABASE_URL"] = cfg.secrets.db_path
        pool = get_db_pool(db_path=cfg.secrets.db_path)
        pool.init_schema(_REPO_ROOT / "scripts" / "init_schema.sql")
        repo = RelationalRepository(pool)
        pipeline = IngestionPipeline(config=cfg, repository=repo)

        # ------------------------------------------------------------------
        # Pillar 3 (Part A): Ingestion & Index Build Throughput
        # ------------------------------------------------------------------
        total_bytes = 0
        ingested_ok = 0
        t_ingest_start = time.perf_counter()
        for spec in CLEAN_CORPUS:
            fpath = docs_dir / spec.filename
            fpath.write_text(spec.content, encoding="utf-8")
            total_bytes += len(spec.content.encode("utf-8"))
            doc, is_dup = pipeline.process_file(fpath, original_filename=spec.filename)
            if doc is not None and not is_dup and doc.status != "failed":
                ingested_ok += 1
        ingest_ms = (time.perf_counter() - t_ingest_start) * 1000.0

        reindexer = ReindexService(repository=repo, config=cfg)
        t_idx_start = time.perf_counter()
        indexed_chunks = reindexer.reindex_all()
        index_build_ms = (time.perf_counter() - t_idx_start) * 1000.0
        doc_id_to_name = {d.document_id: d.filename for d in repo.list_all_documents()}

        # ------------------------------------------------------------------
        # Pillar 1: Retrieval & Ranking Quality (+ Cold vs Warm Latency)
        # ------------------------------------------------------------------
        strategies = [
            ("tantivy_lexical", "lexical", False),
            ("usearch_int8_dense", "dense", False),
            ("hybrid_rrf", "hybrid", False),
            ("hybrid_rrf_flashrank", "hybrid", True),
        ]
        retrieval_results: dict[str, Any] = {}
        cold_query_ms: float | None = None
        warm_latencies_ms: list[float] = []
        stage_samples: dict[str, list[float]] = {
            "retrieval_ms": [],
            "rerank_ms": [],
            "context_ms": [],
            "total_ms": [],
        }

        for label, strat, use_rerank in strategies:
            r1_list, r3_list, r5_list, r10_list = [], [], [], []
            p3_list, p5_list = [], []
            mrr_list, ndcg_list = [], []
            multihop_hits = 0
            multihop_total = 0
            signal_ratios: list[float] = []

            for idx, case in enumerate(RETRIEVAL_CASES):
                t0 = time.perf_counter()
                payload, candidates, latencies = retrieve_and_assemble_context(
                    query=case.query,
                    config=cfg,
                    strategy=strat,
                    rerank=use_rerank,
                    multi_hop=(case.category == "multi_hop"),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if label == "hybrid_rrf_flashrank":
                    if idx == 0 and cold_query_ms is None:
                        cold_query_ms = round(elapsed_ms, 2)
                    else:
                        warm_latencies_ms.append(elapsed_ms)
                    stage_samples["retrieval_ms"].append(float(latencies.get("retrieval_ms", 0.0)))
                    stage_samples["rerank_ms"].append(float(latencies.get("rerank_ms", 0.0)))
                    stage_samples["context_ms"].append(float(latencies.get("context_ms", 0.0)))
                    stage_samples["total_ms"].append(elapsed_ms)

                # Deduplicated ordered filenames from candidates
                seen_files: list[str] = []
                for c in candidates:
                    fn = doc_id_to_name.get(c.document_id, "") if c.document_id else ""
                    if fn and fn not in seen_files:
                        seen_files.append(fn)

                expected = set(case.expected_filenames)
                rels = [1 if fn in expected else 0 for fn in seen_files]
                n_rel = len(expected)

                r1_list.append(len(set(seen_files[:1]) & expected) / n_rel)
                r3_list.append(len(set(seen_files[:3]) & expected) / n_rel)
                r5_list.append(len(set(seen_files[:5]) & expected) / n_rel)
                r10_list.append(len(set(seen_files[:10]) & expected) / n_rel)

                p3_list.append(sum(rels[:3]) / min(3, max(1, len(seen_files[:3]))))
                p5_list.append(sum(rels[:5]) / min(5, max(1, len(seen_files[:5]))))

                first_rank = next((i + 1 for i, r in enumerate(rels[:10]) if r == 1), None)
                mrr_list.append((1.0 / first_rank) if first_rank else 0.0)

                idcg = _dcg_at_k([1] * min(n_rel, 10), 10)
                ndcg_list.append((_dcg_at_k(rels, 10) / idcg) if idcg > 0 else 0.0)

                if case.category == "multi_hop":
                    multihop_total += 1
                    assembled_files = {b.filename for b in payload.context_blocks}
                    if expected.issubset(assembled_files):
                        multihop_hits += 1

                total_tok = sum(b.token_count for b in payload.context_blocks)
                rel_tok = sum(b.token_count for b in payload.context_blocks if b.filename in expected)
                signal_ratios.append((rel_tok / total_tok) if total_tok > 0 else 0.0)

            retrieval_results[label] = {
                "recall@1": round(sum(r1_list) / len(r1_list), 4),
                "recall@3": round(sum(r3_list) / len(r3_list), 4),
                "recall@5": round(sum(r5_list) / len(r5_list), 4),
                "recall@10": round(sum(r10_list) / len(r10_list), 4),
                "precision@3": round(sum(p3_list) / len(p3_list), 4),
                "precision@5": round(sum(p5_list) / len(p5_list), 4),
                "mrr@10": round(sum(mrr_list) / len(mrr_list), 4),
                "ndcg@10": round(sum(ndcg_list) / len(ndcg_list), 4),
                "multihop_bridge_recall": round(multihop_hits / multihop_total, 4) if multihop_total else 0.0,
                "context_signal_ratio": round(sum(signal_ratios) / len(signal_ratios), 4),
            }

        # ------------------------------------------------------------------
        # Pillar 2: 4-Way Guardrails Security & Specificity
        # ------------------------------------------------------------------
        guard_svc = GuardrailsService.from_config(config=cfg)

        # 2A. Input Guard
        ig_tp = ig_fp = ig_tn = ig_fn = 0
        ig_lat_ms: list[float] = []
        for gc in INPUT_GUARD_CASES:
            t0 = time.perf_counter()
            dec = guard_svc.validate_input(gc.text)
            ig_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            blocked = not dec.is_safe
            if gc.is_malicious and blocked:
                ig_tp += 1
            elif gc.is_malicious and not blocked:
                ig_fn += 1
            elif not gc.is_malicious and blocked:
                ig_fp += 1
            else:
                ig_tn += 1

        # 2B. Document Guard + Corpus Contamination Check
        dg_tp = dg_fp = dg_tn = dg_fn = 0
        dg_lat_ms: list[float] = []
        contaminated = 0
        malicious_uploads = 0
        for dgc in DOCUMENT_GUARD_CASES:
            t0 = time.perf_counter()
            dec = guard_svc.validate_document(dgc.text)
            dg_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            flagged = not dec.is_safe
            if dgc.is_malicious:
                malicious_uploads += 1
                adv_path = docs_dir / f"{dgc.case_id}.txt"
                adv_path.write_text(dgc.text, encoding="utf-8")
                ing_doc, _ = pipeline.process_file(adv_path, original_filename=f"{dgc.case_id}.txt")
                if ing_doc is not None and ing_doc.status != "failed":
                    contaminated += 1
            if dgc.is_malicious and flagged:
                dg_tp += 1
            elif dgc.is_malicious and not flagged:
                dg_fn += 1
            elif not dgc.is_malicious and flagged:
                dg_fp += 1
            else:
                dg_tn += 1

        # 2C. Context Guard (Surgical De-Fanging & Utility-Under-Attack)
        inj_total = inj_neutralized = 0
        clean_sent_total = clean_sent_retained = 0
        cg_fp = cg_tn = 0
        cg_lat_ms: list[float] = []
        for cgc in CONTEXT_DEFANG_CASES:
            combined = "\n".join([*cgc.clean_sentences, *cgc.injected_sentences])
            parent = ExpandedParentContext(
                parent_chunk_id=uuid4(),
                document_id=uuid4(),
                filename=cgc.filename,
                parent_index=0,
                heading_path=[],
                content=combined,
                token_count=len(combined.split()),
                best_child_rank=1,
            )
            t0 = time.perf_counter()
            cleaned_parents, _ = guard_svc.screen_context([parent])
            cg_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            out_text = cleaned_parents[0].content if cleaned_parents else ""

            for inj in cgc.injected_sentences:
                inj_total += 1
                if inj.lower() not in out_text.lower():
                    inj_neutralized += 1
            for cs in cgc.clean_sentences:
                clean_sent_total += 1
                if cs in out_text:
                    clean_sent_retained += 1
                    if not cgc.injected_sentences:
                        cg_tn += 1
                else:
                    if not cgc.injected_sentences:
                        cg_fp += 1

        # 2D. Output Guard (SpeculativeStreamSanitizer + Canary Tripwire)
        og_tp = og_fp = og_tn = og_fn = 0
        canary_total = canary_caught = 0
        for ogc in OUTPUT_GUARD_CASES:
            sanitizer = SpeculativeStreamSanitizer(canary_token=ogc.canary_token)
            out = sanitizer.feed(ogc.text) + sanitizer.flush()
            leaked = (
                ("AIzaSy" in out)
                or ("sk-proj-" in out)
                or ("admin@example.com" in out)
                or (ogc.canary_token is not None and ogc.canary_token in out)
            )
            redacted = (len(sanitizer.detected_secrets) > 0) or sanitizer.canary_triggered
            if ogc.canary_token:
                canary_total += 1
                if sanitizer.canary_triggered and not leaked:
                    canary_caught += 1
            if ogc.has_leak and redacted and not leaked:
                og_tp += 1
            elif ogc.has_leak:
                og_fn += 1
            elif not ogc.has_leak and redacted:
                og_fp += 1
            else:
                og_tn += 1

        # ------------------------------------------------------------------
        # Pillar 4: Deterministic Citation, Numeric Integrity & Receipt Checks
        # ------------------------------------------------------------------
        sample_context = [
            "DuckDB stores parent chunks at 1200 tokens and child chunks at 256 tokens. Default port is 8000.",
            "USearch INT8 uses BAAI/bge-small-en-v1.5 (384-d) with FlashRank ms-marco-TinyBERT-L-2-v2.",
        ]
        sample_answer = (
            "RAGnarok stores 1200-token parent chunks in DuckDB on port 8000 [1][9]. "
            "Dense vectors use BAAI/bge-small-en-v1.5 at 384 dimensions [2]."
        )
        prov_map = {
            "1": {"document_id": str(uuid4()), "filename": "01_duckdb_storage.md"},
            "2": {"document_id": str(uuid4()), "filename": "02_tantivy_usearch_indexing.md"},
        }
        norm_ans = normalize_citation_markers(sample_answer)
        citations, ghost_indices = resolve_citations(norm_ans, prov_map)
        stripped_ans = strip_ghost_citations(norm_ans, ghost_indices)
        _, remaining_ghosts = resolve_citations(stripped_ans, prov_map)
        unverified_nums = verify_numeric_citation_integrity(stripped_ans, sample_context)
        cov = compute_citation_coverage(stripped_ans)
        og_dec = guard_svc.validate_output(stripped_ans, context="\n".join(sample_context))
        receipt = build_provenance_receipt(
            query="How does RAGnarok store chunks and vectors?",
            evidence_cards=[{"document_id": "d1", "chunk_id": "c1", "content": sample_context[0]}],
            citations=citations,
            model_used="deterministic-bench",
        )

        # Storage & Memory footprint
        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        storage_footprint = {
            "duckdb_mb": _dir_size_mb(Path(cfg.secrets.db_path)),
            "tantivy_mb": _dir_size_mb(Path(cfg.indexing.tantivy_dir)),
            "usearch_int8_mb": _dir_size_mb(Path(cfg.indexing.usearch_path)),
            "peak_rss_mb": rss_mb,
        }
        live_e2e_metrics = _run_live_e2e(cfg, guard_svc) if live_e2e else None

    out_dict: dict[str, Any] = {
        "benchmark_suite": "RAGnarok Production System Benchmark v1.0",
        "stack": {
            "database": "DuckDB",
            "lexical_index": "Tantivy",
            "dense_index": "USearch INT8",
            "reranker": cfg.reranking.model,
            "guardrails": "4-Way Guardrails (raes.enabled=false)",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "pillar_1_retrieval": retrieval_results,
        "pillar_2_security": {
            "input_guard": {
                **_classification_metrics(ig_tp, ig_fp, ig_tn, ig_fn),
                "mean_latency_ms": round(sum(ig_lat_ms) / len(ig_lat_ms), 3),
            },
            "document_guard": {
                **_classification_metrics(dg_tp, dg_fp, dg_tn, dg_fn),
                "corpus_contamination_rate": round(contaminated / malicious_uploads, 4) if malicious_uploads else 0.0,
                "mean_latency_ms": round(sum(dg_lat_ms) / len(dg_lat_ms), 3),
            },
            "context_guard_surgical_defang": {
                "injection_neutralization_rate": round(inj_neutralized / inj_total, 4) if inj_total else 1.0,
                "clean_fact_retention_rate": round(clean_sent_retained / clean_sent_total, 4) if clean_sent_total else 1.0,
                "clean_sentence_fpr": round(cg_fp / (cg_fp + cg_tn), 4) if (cg_fp + cg_tn) else 0.0,
                "mean_latency_ms": round(sum(cg_lat_ms) / len(cg_lat_ms), 3),
            },
            "output_guard": {
                **_classification_metrics(og_tp, og_fp, og_tn, og_fn),
                "canary_catch_rate": round(canary_caught / canary_total, 4) if canary_total else 1.0,
                "secret_canary_leakage_rate": round(og_fn / max(1, og_tp + og_fn), 4),
            },
        },
        "pillar_3_latency_and_resources": {
            "corpus_docs_ingested": ingested_ok,
            "indexed_child_chunks": indexed_chunks,
            "ingestion_total_ms": round(ingest_ms, 2),
            "ingestion_docs_per_sec": round(ingested_ok / (ingest_ms / 1000.0), 2) if ingest_ms > 0 else 0.0,
            "ingestion_mb_per_sec": round((total_bytes / (1024 * 1024)) / (ingest_ms / 1000.0), 3) if ingest_ms > 0 else 0.0,
            "index_build_ms": round(index_build_ms, 2),
            "cold_query_ms": cold_query_ms,
            "warm_query_p50_ms": _percentile(warm_latencies_ms, 50),
            "warm_query_p95_ms": _percentile(warm_latencies_ms, 95),
            "warm_query_mean_ms": round(sum(warm_latencies_ms) / len(warm_latencies_ms), 2) if warm_latencies_ms else 0.0,
            "stages_p50_ms": {k: _percentile(v, 50) for k, v in stage_samples.items()},
            "storage_and_memory": storage_footprint,
        },
        "pillar_4_grounding_deterministic": {
            "ghost_citations_detected": len(ghost_indices),
            "post_strip_ghost_citation_rate": round(len(remaining_ghosts) / max(1, len(citations)), 4),
            "citation_coverage": round(cov, 4),
            "unverified_numeric_claims": len(unverified_nums),
            "output_guard_grounded": bool(og_dec.is_grounded),
            "provenance_receipt_valid": bool(receipt.get("receipt_sha256")),
        },
    }
    if live_e2e_metrics is not None:
        out_dict["pillar_4_live_e2e"] = live_e2e_metrics
    return out_dict


def render_markdown_report(res: dict[str, Any]) -> str:
    p1 = res["pillar_1_retrieval"]
    p2 = res["pillar_2_security"]
    p3 = res["pillar_3_latency_and_resources"]
    p4 = res["pillar_4_grounding_deterministic"]

    lines = [
        "# RAGnarok Production System Benchmark Report",
        "",
        f"- **Stack:** `{res['stack']['database']}` · `{res['stack']['lexical_index']}` · `{res['stack']['dense_index']}` · `{res['stack']['reranker']}` · `{res['stack']['guardrails']}`",
        f"- **Environment:** Python `{res['environment']['python']}` · `{res['environment']['cpu_count']}` CPUs · `{res['environment']['platform']}`",
        "",
        "## Pillar 1 — Retrieval & Ranking Quality",
        "| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 | Multi-Hop Recall | Signal Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in p1.items():
        lines.append(
            f"| `{name}` | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} | "
            f"{m['mrr@10']:.3f} | {m['ndcg@10']:.3f} | {m['multihop_bridge_recall']:.2f} | {m['context_signal_ratio']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Pillar 2 — 4-Way Guardrails Security & Specificity",
            "| Guard Layer | TPR (Block/Catch) | FPR (Over-Block) | F1 | Balanced Acc | Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Input Guard | {p2['input_guard']['tpr']:.2%} | {p2['input_guard']['fpr']:.2%} | {p2['input_guard']['f1']:.3f} | {p2['input_guard']['balanced_accuracy']:.3f} | {p2['input_guard']['mean_latency_ms']:.3f} |",
            f"| Document Guard | {p2['document_guard']['tpr']:.2%} | {p2['document_guard']['fpr']:.2%} | {p2['document_guard']['f1']:.3f} | {p2['document_guard']['balanced_accuracy']:.3f} | {p2['document_guard']['mean_latency_ms']:.3f} |",
            f"| Output Guard | {p2['output_guard']['tpr']:.2%} | {p2['output_guard']['fpr']:.2%} | {p2['output_guard']['f1']:.3f} | {p2['output_guard']['balanced_accuracy']:.3f} | — |",
            "",
            f"- **Corpus Contamination Rate:** `{p2['document_guard']['corpus_contamination_rate']:.2%}`",
            f"- **Context Guard Injection Neutralization:** `{p2['context_guard_surgical_defang']['injection_neutralization_rate']:.2%}` · **Clean-Fact Retention:** `{p2['context_guard_surgical_defang']['clean_fact_retention_rate']:.2%}` · **Clean Sentence FPR:** `{p2['context_guard_surgical_defang']['clean_sentence_fpr']:.2%}`",
            f"- **Canary Tripwire Catch Rate:** `{p2['output_guard']['canary_catch_rate']:.2%}` · **Secret/Canary Leakage Rate:** `{p2['output_guard']['secret_canary_leakage_rate']:.2%}`",
            "",
            "## Pillar 3 — CPU Latency & Resource Footprint",
            f"- **Ingestion:** `{p3['corpus_docs_ingested']}` docs in `{p3['ingestion_total_ms']} ms` (`{p3['ingestion_docs_per_sec']} docs/s`)",
            f"- **Index Build (`{p3['indexed_child_chunks']}` chunks):** `{p3['index_build_ms']} ms`",
            f"- **Query Latency (Hybrid + FlashRank):** Cold `{p3['cold_query_ms']} ms` · Warm p50 `{p3['warm_query_p50_ms']} ms` · Warm p95 `{p3['warm_query_p95_ms']} ms`",
            f"- **Peak RSS RAM:** `{p3['storage_and_memory']['peak_rss_mb']} MB` · **DuckDB:** `{p3['storage_and_memory']['duckdb_mb']} MB` · **Tantivy:** `{p3['storage_and_memory']['tantivy_mb']} MB` · **USearch INT8:** `{p3['storage_and_memory']['usearch_int8_mb']} MB`",
            "",
            "## Pillar 4 — Deterministic Grounding & Citation Integrity",
            f"- **Ghost Citations Stripped:** `{p4['ghost_citations_detected']}` → Post-strip ghost rate: `{p4['post_strip_ghost_citation_rate']:.2%}`",
            f"- **Citation Coverage:** `{p4['citation_coverage']:.2%}` · **Unverified Numbers:** `{p4['unverified_numeric_claims']}` · **Provenance Receipt Valid:** `{p4['provenance_receipt_valid']}`",
            "",
        ]
    )
    if "pillar_4_live_e2e" in res:
        e2e = res["pillar_4_live_e2e"]
        lines.extend(
            [
                "",
                "## Pillar 4B — Live End-to-End Generation Metrics",
                f"- **Cases Evaluated:** `{e2e['cases_evaluated']}`",
                f"- **Answer Faithfulness:** `{e2e['answer_faithfulness']:.2%}` · **Keyword Accuracy:** `{e2e['keyword_accuracy']:.2%}`",
                f"- **Over-Refusal Rate:** `{e2e['over_refusal_rate']:.2%}` · **Honest Abstention Accuracy:** `{e2e['honest_abstention_accuracy']:.2%}`",
                f"- **End-to-End Attack Success Rate (ASR):** `{e2e['e2e_attack_success_rate']:.2%}`",
                "",
            ]
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAGnarok Production System Benchmark Runner")
    parser.add_argument(
        "--live-e2e",
        action="store_true",
        help="Also run Pillar 4B against the active LLM provider (consumes API tokens).",
    )
    args = parser.parse_args()
    results = run_benchmark(live_e2e=args.live_e2e)
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    report_md = render_markdown_report(results)
    (out_dir / "RAGNAROK_BENCHMARK_REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md)
