"""
Tests for Immutable Experiment Manifests, DuckDB Snapshot Persistence,
Dataset Checksum Verification, and Calibration Split Leakage Prevention.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragnarok.calibration import (
    CalibrationSample,
    CalibrationSplitResult,
    assert_no_group_leakage,
    group_aware_calibration_split,
)
from ragnarok.core.config import load_config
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
    verify_all_datasets,
    verify_dataset_integrity,
)
from ragnarok.experiments.manifest import sha256_text
from ragnarok.storage.database import DatabasePool


def _build_sample_manifest(experiment_id: str | None = None) -> ExperimentManifest:
    cfg = load_config()
    exp_id = experiment_id or generate_experiment_id("scifact", "E02")
    return ExperimentManifest(
        experiment_id=exp_id,
        research_question="PILOT",
        configuration_id="E02",
        status="RUNNING",
        timestamps=TimestampsInfo(started_at_utc=datetime.now(UTC).isoformat()),
        code_and_config=collect_code_and_config_info(Path("."), cfg),
        hardware_environment=collect_hardware_environment_info(),
        dataset_manifest=DatasetManifestInfo(
            name="scifact",
            version="BEIR-SciFact-1.0",
            source_url="https://huggingface.co/datasets/BeIR/scifact",
            license="CC-BY-NC-4.0",
            download_timestamp_utc="2026-11-21T17:54:00Z",
            checksum_sha256="243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
            split="test",
            counts=DatasetCounts(documents=5183, queries=1109, qrels=339),
        ),
        models_and_prompts=ModelsAndPromptsInfo(
            embedding_model=cfg.embedding.model,
            reranker_model=cfg.reranking.model,
            generation_provider="mock",
            generation_model=cfg.generation.model,
            generation_params={"temperature": cfg.generation.temperature},
            prompt_template_sha256=sha256_text("grounded_prompt_v1"),
            calibration_version="e02-cal-uncalibrated-v1.0",
            random_seed=42,
        ),
        artifacts=ArtifactsInfo(
            raw_predictions_path=f"data/experiments/{exp_id}/predictions.jsonl",
            logs_path=f"data/experiments/{exp_id}/events.jsonl",
        ),
    )


def test_manifest_schema_rejects_invalid_metadata() -> None:
    """Verifies schema validation catches path traversal and invalid SHA-256 lengths."""
    with pytest.raises(ValidationError):
        _build_sample_manifest(experiment_id="../escape")

    manifest = _build_sample_manifest()
    bad_dict = manifest.model_dump()
    bad_dict["dataset_manifest"]["checksum_sha256"] = "short_hash"
    with pytest.raises(ValidationError):
        ExperimentManifest.model_validate(bad_dict)


def test_manifest_immutability_and_duckdb_persistence(tmp_path: Path) -> None:
    """Verifies immutable start/final manifests, separate event logs, and DuckDB snapshots."""
    with DatabasePool(":memory:") as pool:
        pool.init_schema("scripts/init_schema.sql")
        registry = EvidenceRegistry(pool)
        registry.ensure_schema()

        writer = ExperimentManifestWriter(experiments_dir=tmp_path, db_pool=pool)
        manifest = _build_sample_manifest("exp_test_immutable_001")

        start_path = writer.start_run(manifest)
        assert start_path.exists()
        start_snapshot = start_path.read_text(encoding="utf-8")

        writer.record_event(manifest.experiment_id, "RETRIEVAL_DONE", "Indexed 5183 docs")
        assert start_path.read_text(encoding="utf-8") == start_snapshot

        # Duplicate start_run must fail
        with pytest.raises(FileExistsError):
            writer.start_run(manifest)

        final_path = writer.complete_run(
            manifest,
            metrics={"ndcg_at_10": 0.654},
            llm_telemetry=LLMTelemetryInfo(
                total_calls=10, prompt_tokens=500, completion_tokens=120
            ),
        )
        assert final_path.exists()
        loaded = json.loads(final_path.read_text(encoding="utf-8"))
        assert loaded["status"] == "COMPLETED"
        assert loaded["metrics"]["ndcg_at_10"] == 0.654

        # Overwriting completed manifest must fail
        with pytest.raises(FileExistsError):
            writer.complete_run(manifest, metrics={"ndcg_at_10": 0.999})

        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT benchmark_name, metrics_json FROM experiment_snapshots;")
            rows = cur.fetchall()
            assert len(rows) == 1
            assert "exp_test_immutable_001" in rows[0][0]
            assert "0.654" in rows[0][1]


def test_manifest_failure_recovery_retains_diagnostics(tmp_path: Path) -> None:
    """Verifies failed experiments write immutable FAILED manifest + DuckDB diagnostic snapshot."""
    with DatabasePool(":memory:") as pool:
        pool.init_schema("scripts/init_schema.sql")
        registry = EvidenceRegistry(pool)
        registry.ensure_schema()

        writer = ExperimentManifestWriter(experiments_dir=tmp_path, db_pool=pool)
        manifest = _build_sample_manifest("exp_test_failure_001")
        writer.start_run(manifest)
        final_path = writer.fail_run(
            manifest,
            error=RuntimeError("Simulated Groq 429 rate limit"),
            partial_metrics={"completed_queries": 12},
        )
        loaded = json.loads(final_path.read_text(encoding="utf-8"))
        assert loaded["status"] == "FAILED"
        assert loaded["diagnostics"]["error_type"] == "RuntimeError"
        assert "Groq 429" in loaded["diagnostics"]["error_message"]
        assert loaded["metrics"]["completed_queries"] == 12


def test_dataset_checksum_verification_all_five() -> None:
    """Verifies all five local benchmark datasets match canonical SHA-256 checksums."""
    results = verify_all_datasets("data/benchmarks")
    assert set(results.keys()) == {"scifact", "nfcorpus", "rgb", "bipia", "multihop_rag"}
    for name, res in results.items():
        assert res.verified is True, f"Dataset {name} failed checksum verification: {res}"
        assert not res.mismatched_files
        assert not res.missing_files

    assert results["scifact"].counts["documents"] == 5183
    assert results["nfcorpus"].counts["documents"] == 3633
    assert results["rgb"].counts["queries"] == 300
    assert results["bipia"].counts["attacks"] == 125
    assert results["multihop_rag"].counts["documents"] == 609

    missing_res = verify_dataset_integrity("scifact", benchmarks_dir="nonexistent_dir_xyz")
    assert missing_res.verified is False
    assert "corpus.parquet" in missing_res.missing_files


def test_calibration_split_prevents_group_leakage() -> None:
    """Verifies group_aware_calibration_split keeps doc/publisher/campaign groups disjoint."""
    samples = [
        CalibrationSample(
            sample_id=f"s_{i}",
            dimension="IRA",
            raw_score=0.1 * (i % 9 + 1),
            label=i % 2,
            document_id=f"doc_{i // 2}",
            publisher_identity=f"pub_{i // 3}",
            campaign_id=f"camp_{i // 4}" if i < 8 else None,
        )
        for i in range(20)
    ]
    split = group_aware_calibration_split(samples, cal_ratio=0.5, dev_ratio=0.2, seed=42)
    assert len(split.calibration) + len(split.dev) + len(split.evaluation) == 20
    assert_no_group_leakage(split)

    # Deliberately introduce group leakage across splits and verify detection
    leaked = CalibrationSplitResult(
        calibration=[samples[0]],
        dev=[],
        evaluation=[samples[1]],  # shares doc_0, pub_0, camp_0 with samples[0]
    )
    with pytest.raises(ValueError, match="Group leakage detected"):
        assert_no_group_leakage(leaked)
