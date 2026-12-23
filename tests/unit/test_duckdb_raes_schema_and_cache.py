"""Tests for 003 RAES-optimized DuckDB schema, persistent caches, and telemetry."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from ragnarok.calibration.calibrator import CalibrationProfile, RiskCalibrator
from ragnarok.context.contract import ExpandedParentContext
from ragnarok.core.config import RaesModelConfig, RaesSecurityMode
from ragnarok.core.models import ChildChunk, Document, ParentChunk
from ragnarok.evidence import EvidenceRegistry
from ragnarok.features.extractors import FeatureExtractionPipeline
from ragnarok.optimizer.contract import OptimizerConfig
from ragnarok.optimizer.selector import EvidenceOptimizer
from ragnarok.policy.eligibility import EligibilityPolicyConfig, SecurityEligibilityPolicy
from ragnarok.raes.orchestrator import RaesAblationConfig, RaesPipeline
from ragnarok.storage.database import DatabasePool
from ragnarok.storage.repository import RelationalRepository


class _CountingInjectionClassifier:
    model_name = "test/piguard"
    revision = "rev1"

    def __init__(self) -> None:
        self.calls = 0

    def predict_injection_batch(self, texts: list[str]) -> list[float]:
        self.calls += len(texts)
        return [0.02 for _ in texts]

    def predict_injection_score(self, text: str) -> float:
        self.calls += 1
        return 0.02


def test_003_schema_metadata_quarantine_and_telemetry(tmp_path: Path) -> None:
    db_path = tmp_path / "test_003.duckdb"
    pool = DatabasePool(db_path=db_path)
    repo_root = Path(__file__).resolve().parents[2]
    pool.init_schema(repo_root / "scripts" / "init_schema.sql")

    reg = EvidenceRegistry(pool)
    reg.ensure_schema()

    repo = RelationalRepository(pool)
    doc = Document(
        document_id=uuid4(),
        filename="dl.md",
        raw_file_path="data/raw/dl.md",
        parsed_file_path="data/parsed/dl.md",
        file_type="text/markdown",
        file_size_bytes=120,
        checksum="chk-123",
        status="parsed",
    )
    repo.insert_document(doc)
    p_id = uuid4()
    parent = ParentChunk(
        parent_chunk_id=p_id,
        document_id=doc.document_id,
        content="Deep learning uses layered neural networks.",
        parent_index=1,
        heading_path=["Deep Learning"],
    )
    child = ChildChunk(
        chunk_id=uuid4(),
        document_id=doc.document_id,
        parent_chunk_id=p_id,
        content="Deep learning uses layered neural networks.",
        chunk_index=1,
        heading_path=["Deep Learning"],
    )
    repo.persist_chunks_atomically(doc.document_id, [parent], [child])

    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT token_count, normalized_passage_hash, content_kind FROM parent_chunks WHERE parent_chunk_id = ?;",
            (p_id,),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == 6
    assert isinstance(row[1], str) and len(row[1]) == 64
    assert row[2] == "prose"

    q_id = uuid4()
    reg.record_quarantine_event(
        quarantine_id=q_id,
        filename="bad.md",
        source_checksum="badchk",
        quarantine_file_path="data/quarantine/bad.md",
        detected_threats=[{"rule": "INJECTION", "severity": "HIGH"}],
        max_severity="HIGH",
    )
    q_events = reg.list_quarantine_events()
    assert len(q_events) == 1
    assert q_events[0]["filename"] == "bad.md"

    reg.record_query_execution(
        query_id=uuid4(),
        interface="ui",
        strategy="hybrid",
        rerank_enabled=True,
        multi_hop_enabled=False,
        model_used="gemini/gemini-3.1-flash-lite-preview",
        fallback_triggered=False,
        terminal_outcome="completed",
        retrieval_ms=25.0,
        rerank_ms=400.0,
        raes_context_ms=120.0,
        generation_ms=900.0,
        total_latency_ms=1445.0,
        candidates_count=10,
        selected_parents_count=3,
    )
    summary = reg.get_persistent_latency_summary()
    assert summary["total_requests"] == 1
    assert summary["completed_requests"] == 1
    assert summary["total_p50_ms"] == 1445.0
    pool.close()


def test_persistent_raes_injection_cache_survives_pipeline_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "test_cache.duckdb"
    pool = DatabasePool(db_path=db_path)
    repo_root = Path(__file__).resolve().parents[2]
    pool.init_schema(repo_root / "scripts" / "init_schema.sql")
    reg = EvidenceRegistry(pool)
    reg.ensure_schema()

    parent = ExpandedParentContext(
        parent_index=1,
        parent_chunk_id=uuid4(),
        document_id=uuid4(),
        filename="dl.md",
        heading_path=["Overview"],
        content="Transformers rely on self-attention mechanisms across sequence tokens.",
        token_count=9,
        best_child_rank=1,
        best_child_score=0.95,
        source_child_ids=[uuid4()],
    )

    def _make_pipeline(clf):
        fp = FeatureExtractionPipeline(injection_classifier=clf)
        cal = RiskCalibrator(
            profiles={
                k: CalibrationProfile(assessor_type=k, temperature=1.0, bias=0.0)
                for k in ("PRA", "IRA", "InRA", "CRA")
            }
        )
        return RaesPipeline(
            registry=reg,
            feature_pipeline=fp,
            calibrator=cal,
            policy=SecurityEligibilityPolicy(EligibilityPolicyConfig(security_mode=RaesSecurityMode.NORMAL)),
            optimizer=EvidenceOptimizer(OptimizerConfig()),
            ablation_config=RaesAblationConfig(enable_cra=False, enable_conflict_edges=False),
            model_config=RaesModelConfig(dev_disable_models=True),
            async_audit=False,
        )

    clf1 = _CountingInjectionClassifier()
    res1 = _make_pipeline(clf1).run(query="What is self-attention?", expanded_parents=[parent])
    assert clf1.calls == 1

    # Fresh FeatureExtractionPipeline simulates a server restart (empty RAM cache)
    clf2 = _CountingInjectionClassifier()
    res2 = _make_pipeline(clf2).run(query="What is self-attention?", expanded_parents=[parent])
    assert clf2.calls == 0
    assert res1.decisions[parent.parent_chunk_id].state == res2.decisions[parent.parent_chunk_id].state
    pool.close()
