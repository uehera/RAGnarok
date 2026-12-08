"""
Reproducibility, Provenance, Artifact Integrity, and Failure-Handling Tests (Mission B2).

Covers all 10 B2.7 verification criteria using synthetic fixtures and tmp_path,
without touching protected DuckDB databases or executing EXP-01..EXP-05.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from ragnarok.core.config import load_config
from ragnarok.evidence import EvidenceRegistry
from ragnarok.experiments import (
    MANIFEST_VERSION,
    ArtifactManager,
    ArtifactsInfo,
    DatasetCounts,
    DatasetManifestInfo,
    ExperimentManifest,
    ExperimentManifestWriter,
    ExperimentRunConfig,
    ModelsAndPromptsInfo,
    SeedManager,
    TimestampsInfo,
    canonical_json_dumps,
    collect_code_and_config_info,
    collect_hardware_environment_info,
    collect_safe_env_vars,
    deterministic_sort,
    filter_safe_environment_metadata,
)
from ragnarok.experiments.manifest import sha256_text
from ragnarok.retrieval.contract import ChildResultCandidate
from ragnarok.retrieval.fusion import reciprocal_rank_fusion
from ragnarok.storage.database import DatabasePool, get_db_pool


def _make_manifest(exp_id: str, run_dir: Path) -> ExperimentManifest:
    cfg = load_config()
    return ExperimentManifest(
        experiment_id=exp_id,
        run_id="run_test_001",
        config_fingerprint=sha256_text("cfg_v1"),
        research_question="PILOT",
        configuration_id="E03",
        status="RUNNING",
        timestamps=TimestampsInfo(started_at_utc=datetime.now(UTC).isoformat()),
        code_and_config=collect_code_and_config_info(Path("."), cfg),
        hardware_environment=collect_hardware_environment_info(),
        environment_vars=collect_safe_env_vars({"RAGNAROK_MODE": "test", "GROQ_API_KEY": "secret"}),
        dataset_manifest=DatasetManifestInfo(
            name="scifact",
            version="BEIR-SciFact-1.0",
            source_url="https://huggingface.co/datasets/BeIR/scifact",
            license="CC-BY-NC-4.0",
            download_timestamp_utc="2026-11-21T17:54:00Z",
            checksum_sha256="243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
            split="test",
            counts=DatasetCounts(documents=10, queries=2, qrels=2),
        ),
        models_and_prompts=ModelsAndPromptsInfo(
            embedding_model=cfg.embedding.model,
            reranker_model=cfg.reranking.model,
            generation_provider="mock",
            generation_model=cfg.generation.model,
            generation_params={"temperature": cfg.generation.temperature},
            prompt_template_sha256=sha256_text("prompt_v1"),
            calibration_version="cal-v2.0",
            random_seed=42,
        ),
        artifacts=ArtifactsInfo(
            raw_predictions_path=str(run_dir / "predictions.jsonl"),
            logs_path=str(run_dir / "events.jsonl"),
        ),
    )


def test_b2_config_fingerprint_stability_diff_and_validation() -> None:
    """1. Identical config + seed produce identical fingerprints; diffs & invalid configs fail."""
    app_cfg = load_config()
    cfg1 = ExperimentRunConfig.from_app_config(
        experiment_id="exp_b2_01",
        configuration_id="E03",
        dataset_id="scifact",
        dataset_version="BEIR-SciFact-1.0",
        app_config=app_cfg,
        seed=42,
        environment_metadata={"B2_ENV": "cpu", "OPENAI_API_KEY": "must_strip"},
    )
    cfg2 = ExperimentRunConfig.from_app_config(
        experiment_id="exp_b2_01",
        configuration_id="E03",
        dataset_id="scifact",
        dataset_version="BEIR-SciFact-1.0",
        app_config=app_cfg,
        seed=42,
        environment_metadata={"B2_ENV": "cpu"},
    )
    assert cfg1.fingerprint() == cfg2.fingerprint()
    assert "OPENAI_API_KEY" not in cfg1.environment_metadata

    cfg3 = cfg1.model_copy(update={"seed": 99})
    assert cfg3.fingerprint() != cfg1.fingerprint()
    assert "seed" in cfg1.diff(cfg3)

    with pytest.raises(KeyError):
        ExperimentRunConfig.from_app_config(
            experiment_id="exp_b2_invalid",
            configuration_id="E99_INVALID",
            dataset_id="scifact",
            dataset_version="1.0",
        )

    with pytest.raises(ValidationError):
        ExperimentRunConfig(
            experiment_id="exp_b2_invalid",
            configuration_id="E99_INVALID",
            dataset_id="scifact",
            dataset_version="1.0",
            raes=cfg1.raes,
        )


def test_b2_seed_manager_reproducibility_and_distinguishability() -> None:
    """2 & 3. Derived seeds are reproducible and distinct across different master seeds."""
    sm_a1 = SeedManager(42)
    sm_a2 = SeedManager(42)
    sm_b = SeedManager(43)

    assert sm_a1.derive_seed("retrieval") == sm_a2.derive_seed("retrieval")
    assert sm_a1.derive_seed("retrieval") != sm_b.derive_seed("retrieval")

    seq_a1 = [sm_a1.get_rng("sampling").random() for _ in range(5)]
    seq_a2 = [sm_a2.get_rng("sampling").random() for _ in range(5)]
    seq_b = [sm_b.get_rng("sampling").random() for _ in range(5)]
    assert seq_a1 == seq_a2
    assert seq_a1 != seq_b

    report = sm_a1.apply_global_seeds()
    assert report.master_seed == 42
    assert report.python_seeded is True
    assert "dataset_sampling" in report.derived_seeds


def test_b2_deterministic_sorting_and_rrf_tie_breaking() -> None:
    """4. Stable sorting & RRF tie-breaking produce identical order regardless of input order."""
    items_1 = [{"id": "b", "score": 1.0}, {"id": "a", "score": 1.0}, {"id": "c", "score": 2.0}]
    items_2 = [{"id": "a", "score": 1.0}, {"id": "b", "score": 1.0}, {"id": "c", "score": 2.0}]
    s1 = deterministic_sort(
        items_1, key=lambda x: -float(x["score"]), tie_breaker=lambda x: x["id"]
    )
    s2 = deterministic_sort(
        items_2, key=lambda x: -float(x["score"]), tie_breaker=lambda x: x["id"]
    )
    assert [x["id"] for x in s1] == ["c", "a", "b"]
    assert s1 == s2

    uid_a = UUID("00000000-0000-0000-0000-000000000001")
    uid_b = UUID("00000000-0000-0000-0000-000000000002")
    doc_id = UUID("11111111-1111-1111-1111-111111111111")
    parent_id = UUID("22222222-2222-2222-2222-222222222222")

    cand_a = ChildResultCandidate(
        chunk_id=uid_a,
        parent_chunk_id=parent_id,
        document_id=doc_id,
        content="alpha",
        bm25_rank=1,
    )
    cand_b = ChildResultCandidate(
        chunk_id=uid_b,
        parent_chunk_id=parent_id,
        document_id=doc_id,
        content="beta",
        dense_rank=1,
    )
    fused_1 = reciprocal_rank_fusion([cand_a], [cand_b], k=60)
    fused_2 = reciprocal_rank_fusion([cand_b], [cand_a], k=60)
    assert [c.chunk_id for c in fused_1] == [uid_a, uid_b]
    assert [c.chunk_id for c in fused_2] == [uid_a, uid_b]


def test_b2_manifest_serialization_and_artifact_integrity(tmp_path: Path) -> None:
    """5, 6, 7. Canonical manifest serialization, reproducible hashes, and non-overwriting dirs."""
    payload_a = {"b": [1, 2], "a": {"z": 1, "y": 2}}
    payload_b = {"a": {"y": 2, "z": 1}, "b": [1, 2]}
    assert canonical_json_dumps(payload_a) == canonical_json_dumps(payload_b)

    mgr = ArtifactManager(tmp_path)
    run_id_1, dir_1 = mgr.allocate_run_dir("exp_b2_art", run_id="run_001")
    assert run_id_1 == "run_001"

    with pytest.raises(FileExistsError):
        mgr.allocate_run_dir("exp_b2_art", run_id="run_001")

    _, dir_2 = mgr.allocate_run_dir("exp_b2_art", run_id="run_002")
    rec_1 = mgr.write_json_artifact(dir_1, "metrics.json", payload_a)
    rec_2 = mgr.write_json_artifact(dir_2, "metrics.json", payload_b)
    assert rec_1.sha256 == rec_2.sha256

    ok, errs = mgr.verify_artifacts(dir_1, {"metrics.json": rec_1.sha256})
    assert ok is True
    assert errs == []


def test_b2_failed_run_recording_and_missing_metadata_handling(tmp_path: Path) -> None:
    """8 & 9. Failed runs record PARTIAL_RUN marker and FAILED manifest; secrets are filtered."""
    safe = filter_safe_environment_metadata({"RAGNAROK_ENV": "test", "GROQ_API_KEY": "secret123"})
    assert safe == {"RAGNAROK_ENV": "test"}

    with DatabasePool(":memory:") as pool:
        pool.init_schema("scripts/init_schema.sql")
        EvidenceRegistry(pool).ensure_schema()

        writer = ExperimentManifestWriter(experiments_dir=tmp_path, db_pool=pool)
        manifest = _make_manifest("exp_b2_fail_001", tmp_path / "exp_b2_fail_001")
        assert manifest.manifest_version == MANIFEST_VERSION
        assert "GROQ_API_KEY" not in manifest.environment_vars

        writer.start_run(manifest)
        (tmp_path / "exp_b2_fail_001" / "partial_output.json").write_text("{}", encoding="utf-8")
        final_path = writer.fail_run(
            manifest,
            RuntimeError("synthetic dataset missing"),
            partial_metrics={"completed_batches": 0},
        )
        saved = json.loads(final_path.read_text(encoding="utf-8"))
        assert saved["status"] == "FAILED"
        assert saved["diagnostics"]["error_type"] == "RuntimeError"
        assert "partial_output.json" in saved["diagnostics"]["partial_artifacts"]
        assert (tmp_path / "exp_b2_fail_001" / "PARTIAL_RUN.marker.json").exists()

    with pytest.raises(ValidationError):
        ExperimentManifest.model_validate({"experiment_id": "only_id"})


def test_b2_preserves_b1_database_isolation(isolated_db_pool: DatabasePool) -> None:
    """10. B1 production DuckDB path protection remains enforced during B2 tests."""
    with pytest.raises(PermissionError):
        DatabasePool(db_path="data/db/ragnarok.duckdb")
    with pytest.raises(PermissionError):
        get_db_pool(db_path="data/ragnarok.duckdb")

    with isolated_db_pool.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT 1;")
        assert cur.fetchone() == (1,)
