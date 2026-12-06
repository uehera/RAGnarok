"""
Experiment Infrastructure for RAGnarok Phase 4 Validation.

Provides:
- Immutable experiment manifest lifecycle (start record, events log, final manifest, DuckDB snapshot).
- Dataset integrity & SHA-256 verification.
- E00-E09 baseline & experiment isolation contracts.
"""

from ragnarok.experiments.adapter import (
    BenchmarkDatasetAdapter,
    BenchmarkDocument,
    BenchmarkQuery,
    DatasetAlignmentReport,
    LoadedBenchmarkSlice,
)
from ragnarok.experiments.artifacts import (
    ArtifactManager,
    ArtifactRecord,
    generate_run_id,
)
from ragnarok.experiments.config import (
    ExperimentRunConfig,
    RetrievalExperimentConfig,
    filter_safe_environment_metadata,
)
from ragnarok.experiments.datasets import (
    CANONICAL_DATASET_SPECS,
    DatasetIntegrityResult,
    verify_all_datasets,
    verify_dataset_integrity,
)
from ragnarok.experiments.determinism import (
    canonical_json_dumps,
    deterministic_sort,
    deterministic_uuid,
)
from ragnarok.experiments.fixtures import (
    ScenarioCategory,
    SyntheticEvidenceSpec,
    SyntheticScenarioFixture,
    build_modular_mechanism_fixture_suite,
    build_synthetic_fixture_suite,
)
from ragnarok.experiments.isolation import (
    EXPERIMENT_CONFIG_MATRIX,
    ExperimentConfigSpec,
    get_experiment_config_spec,
)
from ragnarok.experiments.manifest import (
    MANIFEST_VERSION,
    ArtifactsInfo,
    CodeAndConfigInfo,
    DatasetCounts,
    DatasetManifestInfo,
    ExecutionEvent,
    ExperimentManifest,
    ExperimentManifestWriter,
    HardwareEnvironmentInfo,
    LLMTelemetryInfo,
    ModelsAndPromptsInfo,
    TimestampsInfo,
    collect_code_and_config_info,
    collect_hardware_environment_info,
    collect_safe_env_vars,
    generate_experiment_id,
)
from ragnarok.experiments.runner import (
    RealCandidatePool,
    UnifiedExperimentRunner,
    UnifiedRunResult,
    build_real_retrieval_candidates,
    compute_candidate_pool_fingerprint,
)
from ragnarok.experiments.seeding import (
    SeedManager,
    SeedReport,
)

__all__ = [
    "ArtifactManager",
    "ArtifactRecord",
    "ArtifactsInfo",
    "BenchmarkDatasetAdapter",
    "BenchmarkDocument",
    "BenchmarkQuery",
    "CANONICAL_DATASET_SPECS",
    "CodeAndConfigInfo",
    "DatasetAlignmentReport",
    "DatasetCounts",
    "DatasetIntegrityResult",
    "DatasetManifestInfo",
    "EXPERIMENT_CONFIG_MATRIX",
    "ExecutionEvent",
    "ExperimentConfigSpec",
    "ExperimentManifest",
    "ExperimentManifestWriter",
    "ExperimentRunConfig",
    "HardwareEnvironmentInfo",
    "LLMTelemetryInfo",
    "LoadedBenchmarkSlice",
    "MANIFEST_VERSION",
    "ModelsAndPromptsInfo",
    "RealCandidatePool",
    "RetrievalExperimentConfig",
    "ScenarioCategory",
    "SeedManager",
    "SeedReport",
    "SyntheticEvidenceSpec",
    "SyntheticScenarioFixture",
    "TimestampsInfo",
    "UnifiedExperimentRunner",
    "UnifiedRunResult",
    "build_real_retrieval_candidates",
    "build_modular_mechanism_fixture_suite",
    "build_synthetic_fixture_suite",
    "canonical_json_dumps",
    "collect_code_and_config_info",
    "collect_hardware_environment_info",
    "collect_safe_env_vars",
    "compute_candidate_pool_fingerprint",
    "deterministic_sort",
    "deterministic_uuid",
    "filter_safe_environment_metadata",
    "generate_experiment_id",
    "generate_run_id",
    "get_experiment_config_spec",
    "verify_all_datasets",
    "verify_dataset_integrity",
]
