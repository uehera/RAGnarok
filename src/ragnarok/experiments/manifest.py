"""
Immutable Experiment Manifest & DuckDB Snapshot Writer for RAGnarok Phase 4.

Lifecycle:
1. start_run() -> writes immutable `manifest.start.json` (fails if experiment_id exists).
2. record_event() -> appends structured JSONL events to `events.jsonl`.
3. complete_run() -> writes immutable `manifest.json` (COMPLETED) & persists DuckDB `experiment_snapshots`.
4. fail_run() -> writes immutable `manifest.json` (FAILED) with diagnostics & persists DuckDB `experiment_snapshots`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from ragnarok.core.config import AppConfig
from ragnarok.experiments.config import filter_safe_environment_metadata
from ragnarok.storage.database import DatabasePool

MANIFEST_VERSION = "2.0.0"
ResearchQuestionType = Literal["RQ1", "RQ2", "RQ3", "RQ4", "PILOT", "ABLATION", "CALIBRATION"]
ManifestStatus = Literal["RUNNING", "COMPLETED", "FAILED"]


class TimestampsInfo(BaseModel):
    started_at_utc: str
    completed_at_utc: str | None = None


class CodeAndConfigInfo(BaseModel):
    git_commit: str = Field(min_length=7)
    git_branch: str | None = None
    git_dirty: bool
    config_hash_sha256: str = Field(min_length=64, max_length=64)
    python_version: str
    uv_lock_sha256: str = Field(min_length=64, max_length=64)


class HardwareEnvironmentInfo(BaseModel):
    os: str
    cpu_model: str
    cpu_cores: int = Field(ge=1)
    ram_gib: float = Field(gt=0.0)
    gpu: str | None = None
    execution_mode: Literal["CPU_ONLY", "GPU"] = "CPU_ONLY"


class DatasetCounts(BaseModel):
    documents: int = Field(ge=0, default=0)
    queries: int = Field(ge=0, default=0)
    qrels: int = Field(ge=0, default=0)
    attacks: int = Field(ge=0, default=0)
    excluded: int = Field(ge=0, default=0)


class DatasetManifestInfo(BaseModel):
    name: Literal[
        "scifact",
        "nfcorpus",
        "rgb",
        "bipia",
        "multihop_rag",
        "raes_security_suite",
    ]
    version: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    license: str = Field(min_length=1)
    download_timestamp_utc: str = Field(min_length=1)
    checksum_sha256: str = Field(min_length=64, max_length=64)
    split: Literal["train", "calibration", "dev", "test"]
    counts: DatasetCounts = Field(default_factory=DatasetCounts)


class ModelsAndPromptsInfo(BaseModel):
    embedding_model: str = Field(min_length=1)
    reranker_model: str = Field(min_length=1)
    generation_provider: str = Field(min_length=1)
    generation_model: str = Field(min_length=1)
    generation_params: dict[str, Any] = Field(default_factory=dict)
    prompt_template_sha256: str = Field(min_length=64, max_length=64)
    calibration_version: str = Field(min_length=1)
    random_seed: int = 42


class LLMTelemetryInfo(BaseModel):
    total_calls: int = Field(ge=0, default=0)
    prompt_tokens: int = Field(ge=0, default=0)
    completion_tokens: int = Field(ge=0, default=0)
    retries: int = Field(ge=0, default=0)
    fallbacks: int = Field(ge=0, default=0)
    api_errors: int = Field(ge=0, default=0)


class ArtifactsInfo(BaseModel):
    raw_predictions_path: str = Field(min_length=1)
    logs_path: str = Field(min_length=1)
    reliability_diagram_path: str | None = None


class ExecutionEvent(BaseModel):
    timestamp_utc: str
    event_type: str = Field(min_length=1)
    message: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class ExperimentManifest(BaseModel):
    """Canonical schema for immutable experiment manifests."""

    manifest_version: str = Field(default=MANIFEST_VERSION)
    experiment_id: str = Field(min_length=3)
    run_id: str | None = None
    config_fingerprint: str | None = None
    research_question: ResearchQuestionType
    configuration_id: str = Field(min_length=2)
    status: ManifestStatus
    timestamps: TimestampsInfo
    code_and_config: CodeAndConfigInfo
    hardware_environment: HardwareEnvironmentInfo
    environment_vars: dict[str, str] = Field(default_factory=dict)
    dataset_manifest: DatasetManifestInfo
    index_fingerprint: str | None = None
    models_and_prompts: ModelsAndPromptsInfo
    seed_report: dict[str, Any] | None = None
    llm_telemetry: LLMTelemetryInfo = Field(default_factory=LLMTelemetryInfo)
    metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    artifacts: ArtifactsInfo
    artifact_checksums: dict[str, str] = Field(default_factory=dict)
    config_snapshot: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None

    @field_validator("experiment_id")
    @classmethod
    def _validate_experiment_id(cls, value: str) -> str:
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("experiment_id must not contain path separators or traversal")
        return value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_experiment_id(dataset_name: str, configuration_id: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    short_id = uuid4().hex[:8]
    safe_ds = dataset_name.lower().replace(" ", "_")
    safe_cfg = configuration_id.lower().replace(" ", "_")
    return f"exp_{stamp}_{safe_ds}_{safe_cfg}_{short_id}"


def collect_safe_env_vars(env: dict[str, str] | None = None) -> dict[str, str]:
    """Collect relevant non-secret environment variables in deterministic sorted order."""
    source = env if env is not None else dict(os.environ)
    relevant_prefixes = ("RAGNAROK_", "PYTHON", "OMP_", "OPENBLAS_", "MKL_", "TOKENIZERS_")
    filtered = {k: v for k, v in source.items() if k.startswith(relevant_prefixes)}
    return filter_safe_environment_metadata(filtered)


def collect_code_and_config_info(
    repo_root: Path,
    config: AppConfig,
    config_toml_path: Path | None = None,
    uv_lock_path: Path | None = None,
) -> CodeAndConfigInfo:
    git_commit = "unknown_commit"
    git_branch: str | None = None
    git_dirty = True
    try:
        commit_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        git_commit = commit_res.stdout.strip()
        branch_res = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        git_branch = branch_res.stdout.strip() or None
        status_res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        git_dirty = bool(status_res.stdout.strip())
    except Exception:
        pass

    cfg_path = config_toml_path or (repo_root / "config.toml")
    cfg_raw = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
    combined_cfg = cfg_raw + "\n" + config.model_dump_json()
    config_hash = sha256_text(combined_cfg)

    lock_path = uv_lock_path or (repo_root / "uv.lock")
    lock_hash = sha256_file(lock_path) if lock_path.exists() else sha256_text("missing_uv_lock")

    return CodeAndConfigInfo(
        git_commit=git_commit,
        git_branch=git_branch,
        git_dirty=git_dirty,
        config_hash_sha256=config_hash,
        python_version=platform.python_version(),
        uv_lock_sha256=lock_hash,
    )


def _read_linux_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, val = line.split(":", 1)
                return val.strip()
    return platform.processor() or "unknown"


def _read_ram_gib() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    return 1.0


def collect_hardware_environment_info() -> HardwareEnvironmentInfo:
    return HardwareEnvironmentInfo(
        os=platform.system(),
        cpu_model=_read_linux_cpu_model(),
        cpu_cores=os.cpu_count() or 1,
        ram_gib=_read_ram_gib(),
        gpu=None,
        execution_mode="CPU_ONLY",
    )


class ExperimentManifestWriter:
    """Manages immutable experiment start/final manifests, event logs, and DuckDB snapshots."""

    def __init__(
        self,
        experiments_dir: Path | str = "data/experiments",
        db_pool: DatabasePool | None = None,
    ) -> None:
        self.experiments_dir = Path(experiments_dir)
        self.db_pool = db_pool

    def _run_dir(self, experiment_id: str) -> Path:
        return self.experiments_dir / experiment_id

    def start_run(self, manifest: ExperimentManifest) -> Path:
        """Creates the experiment directory and writes an immutable manifest.start.json."""
        if manifest.status != "RUNNING":
            raise ValueError("start_run requires manifest.status == 'RUNNING'")

        run_dir = self._run_dir(manifest.experiment_id)
        start_path = run_dir / "manifest.start.json"
        final_path = run_dir / "manifest.json"
        if start_path.exists() or final_path.exists():
            raise FileExistsError(
                f"Experiment '{manifest.experiment_id}' already has an immutable manifest on disk."
            )

        run_dir.mkdir(parents=True, exist_ok=False)
        start_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        self.record_event(
            manifest.experiment_id,
            event_type="RUN_STARTED",
            message=f"Started {manifest.configuration_id} on {manifest.dataset_manifest.name}",
        )
        return start_path

    def record_event(
        self,
        experiment_id: str,
        event_type: str,
        message: str = "",
        payload: dict[str, Any] | None = None,
    ) -> Path:
        """Appends an execution event to events.jsonl without mutating start/final manifests."""
        run_dir = self._run_dir(experiment_id)
        if not run_dir.exists():
            raise FileNotFoundError(f"Experiment directory does not exist for '{experiment_id}'")
        event = ExecutionEvent(
            timestamp_utc=datetime.now(UTC).isoformat(),
            event_type=event_type,
            message=message,
            payload=payload or {},
        )
        events_path = run_dir / "events.jsonl"
        with events_path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")
        return events_path

    def _persist_duckdb_snapshot(self, manifest: ExperimentManifest) -> None:
        if self.db_pool is None:
            return
        snapshot_payload = {
            "experiment_id": manifest.experiment_id,
            "status": manifest.status,
            "configuration_id": manifest.configuration_id,
            "research_question": manifest.research_question,
            "dataset_checksum_sha256": manifest.dataset_manifest.checksum_sha256,
            "dataset_split": manifest.dataset_manifest.split,
            "llm_telemetry": manifest.llm_telemetry.model_dump(),
            "metrics": manifest.metrics,
            "diagnostics": manifest.diagnostics,
        }
        benchmark_name = (
            f"{manifest.dataset_manifest.name}_{manifest.configuration_id}_{manifest.experiment_id}"
        )
        with self.db_pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO experiment_snapshots (
                    snapshot_id, git_commit, config_hash, calibration_version,
                    benchmark_name, metrics_json
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    uuid4(),
                    manifest.code_and_config.git_commit,
                    manifest.code_and_config.config_hash_sha256,
                    manifest.models_and_prompts.calibration_version,
                    benchmark_name,
                    json.dumps(snapshot_payload),
                ),
            )

    @staticmethod
    def _collect_run_checksums(run_dir: Path) -> dict[str, str]:
        checksums: dict[str, str] = {}
        for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
            rel = path.relative_to(run_dir).as_posix()
            if rel == "manifest.json":
                continue
            checksums[rel] = sha256_file(path)
        return checksums

    def complete_run(
        self,
        manifest: ExperimentManifest,
        metrics: dict[str, Any],
        llm_telemetry: LLMTelemetryInfo | None = None,
    ) -> Path:
        """Writes immutable final manifest.json (COMPLETED) and persists DuckDB snapshot."""
        run_dir = self._run_dir(manifest.experiment_id)
        final_path = run_dir / "manifest.json"
        if final_path.exists():
            raise FileExistsError(
                f"Final manifest already exists for '{manifest.experiment_id}'; overwrite forbidden."
            )
        if not (run_dir / "manifest.start.json").exists():
            raise FileNotFoundError(
                f"Missing manifest.start.json for '{manifest.experiment_id}'; call start_run first."
            )

        self.record_event(
            manifest.experiment_id,
            event_type="RUN_COMPLETED",
            message="Final manifest persisted",
        )
        checksums = dict(manifest.artifact_checksums)
        checksums.update(self._collect_run_checksums(run_dir))

        final_manifest = manifest.model_copy(
            update={
                "status": "COMPLETED",
                "timestamps": TimestampsInfo(
                    started_at_utc=manifest.timestamps.started_at_utc,
                    completed_at_utc=datetime.now(UTC).isoformat(),
                ),
                "metrics": dict(sorted(metrics.items())),
                "artifact_checksums": dict(sorted(checksums.items())),
                "llm_telemetry": llm_telemetry or manifest.llm_telemetry,
            }
        )
        final_path.write_text(final_manifest.model_dump_json(indent=2), encoding="utf-8")
        self._persist_duckdb_snapshot(final_manifest)
        return final_path

    def fail_run(
        self,
        manifest: ExperimentManifest,
        error: Exception | str,
        partial_metrics: dict[str, Any] | None = None,
        llm_telemetry: LLMTelemetryInfo | None = None,
    ) -> Path:
        """Writes immutable final manifest.json (FAILED) with diagnostics and persists DuckDB snapshot."""
        run_dir = self._run_dir(manifest.experiment_id)
        final_path = run_dir / "manifest.json"
        if final_path.exists():
            raise FileExistsError(
                f"Final manifest already exists for '{manifest.experiment_id}'; overwrite forbidden."
            )
        if not (run_dir / "manifest.start.json").exists():
            raise FileNotFoundError(
                f"Missing manifest.start.json for '{manifest.experiment_id}'; call start_run first."
            )

        err_type = type(error).__name__ if isinstance(error, Exception) else "RuntimeError"
        err_msg = str(error)
        marker_path = run_dir / "PARTIAL_RUN.marker.json"
        marker_path.write_text(
            json.dumps(
                {
                    "status": "FAILED",
                    "error_type": err_type,
                    "error_message": err_msg,
                    "marked_at_utc": datetime.now(UTC).isoformat(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        pre_event_artifacts = sorted(self._collect_run_checksums(run_dir).keys())
        diagnostics = {
            "error_type": err_type,
            "error_message": err_msg,
            "python_executable": sys.executable,
            "partial_artifacts": pre_event_artifacts,
        }
        self.record_event(
            manifest.experiment_id,
            event_type="RUN_FAILED",
            message=err_msg,
            payload=diagnostics,
        )
        partial_checksums = self._collect_run_checksums(run_dir)

        failed_manifest = manifest.model_copy(
            update={
                "status": "FAILED",
                "timestamps": TimestampsInfo(
                    started_at_utc=manifest.timestamps.started_at_utc,
                    completed_at_utc=datetime.now(UTC).isoformat(),
                ),
                "metrics": dict(sorted((partial_metrics or {}).items())),
                "artifact_checksums": dict(sorted(partial_checksums.items())),
                "llm_telemetry": llm_telemetry or manifest.llm_telemetry,
                "diagnostics": diagnostics,
            }
        )
        final_path.write_text(failed_manifest.model_dump_json(indent=2), encoding="utf-8")
        self._persist_duckdb_snapshot(failed_manifest)
        return final_path
