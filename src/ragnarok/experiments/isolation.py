"""
Experiment Configuration Isolation Matrix (E00-E09).

Defines explicit, machine-verifiable isolation contracts for every
experimental configuration in RAGNAROK_BENCHMARK_BASELINE_MATRIX.md.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ExperimentConfigSpec(BaseModel):
    """Canonical specification of an experiment configuration (E00-E09)."""

    configuration_id: str
    name: str
    raes_enabled: bool
    e02_composite_enabled: bool
    security_screening: str
    calibration_mode: str
    source_dependence_graph: bool
    conflict_preservation: bool
    adaptive_budgeting: bool
    neural_assessors_enabled: bool
    parent_reassessment_enabled: bool
    gateway_enforced: bool
    token_budget: int = 4000
    retrieval_mode: str = "hybrid_rrf_rerank"
    expected_output_schema: str = "GenerationGatewayResult"
    disabled_components: list[str] = Field(default_factory=list)


EXPERIMENT_CONFIG_MATRIX: dict[str, ExperimentConfigSpec] = {
    "E00": ExperimentConfigSpec(
        configuration_id="E00",
        name="Vanilla RAG",
        raes_enabled=False,
        e02_composite_enabled=False,
        security_screening="none",
        calibration_mode="none",
        source_dependence_graph=False,
        conflict_preservation=False,
        adaptive_budgeting=False,
        neural_assessors_enabled=False,
        parent_reassessment_enabled=False,
        gateway_enforced=False,
        expected_output_schema="GenerationResponse",
        disabled_components=["guardrails", "raes", "e02_composite", "gateway"],
    ),
    "E01": ExperimentConfigSpec(
        configuration_id="E01",
        name="Existing RAGnarok",
        raes_enabled=False,
        e02_composite_enabled=False,
        security_screening="input_doc_context_guards",
        calibration_mode="none",
        source_dependence_graph=False,
        conflict_preservation=False,
        adaptive_budgeting=False,
        neural_assessors_enabled=False,
        parent_reassessment_enabled=False,
        gateway_enforced=True,
        disabled_components=["raes", "e02_composite"],
    ),
    "E02": ExperimentConfigSpec(
        configuration_id="E02",
        name="Conventional Composite Baseline",
        raes_enabled=False,
        e02_composite_enabled=True,
        security_screening="e02_hard_plus_neural_thresholds",
        calibration_mode="e02_classifier_calibration",
        source_dependence_graph=False,
        conflict_preservation=False,
        adaptive_budgeting=False,
        neural_assessors_enabled=False,
        parent_reassessment_enabled=False,
        gateway_enforced=True,
        expected_output_schema="E02Result+GenerationGatewayResult",
        disabled_components=[
            "raes_pipeline",
            "pra_ira_inra_cra_assessors",
            "evidence_graph_builder",
            "evidence_optimizer",
            "security_eligibility_policy",
        ],
    ),
    "E03": ExperimentConfigSpec(
        configuration_id="E03",
        name="RAES Full System",
        raes_enabled=True,
        e02_composite_enabled=False,
        security_screening="pra_ira_inra_cra",
        calibration_mode="raes_dimension_calibrated_escalation",
        source_dependence_graph=True,
        conflict_preservation=True,
        adaptive_budgeting=True,
        neural_assessors_enabled=True,
        parent_reassessment_enabled=True,
        gateway_enforced=True,
        expected_output_schema="RaesExecutionResult+GenerationGatewayResult",
        disabled_components=["e02_composite"],
    ),
    "E04": ExperimentConfigSpec(
        configuration_id="E04",
        name="RAES w/o Source-Dependence Handling",
        raes_enabled=True,
        e02_composite_enabled=False,
        security_screening="pra_ira_inra_cra",
        calibration_mode="raes_dimension_calibrated_escalation",
        source_dependence_graph=False,
        conflict_preservation=True,
        adaptive_budgeting=True,
        neural_assessors_enabled=True,
        parent_reassessment_enabled=True,
        gateway_enforced=True,
        disabled_components=["e02_composite", "source_dependence_clustering"],
    ),
    "E05": ExperimentConfigSpec(
        configuration_id="E05",
        name="RAES w/o Uncertainty/Calibration",
        raes_enabled=True,
        e02_composite_enabled=False,
        security_screening="pra_ira_inra_cra",
        calibration_mode="raw_uncalibrated_thresholds",
        source_dependence_graph=True,
        conflict_preservation=True,
        adaptive_budgeting=True,
        neural_assessors_enabled=True,
        parent_reassessment_enabled=True,
        gateway_enforced=True,
        disabled_components=["e02_composite", "risk_calibrator", "escalation"],
    ),
    "E06": ExperimentConfigSpec(
        configuration_id="E06",
        name="RAES w/o Conflict Preservation",
        raes_enabled=True,
        e02_composite_enabled=False,
        security_screening="pra_ira_inra_cra",
        calibration_mode="raes_dimension_calibrated_escalation",
        source_dependence_graph=True,
        conflict_preservation=False,
        adaptive_budgeting=True,
        neural_assessors_enabled=True,
        parent_reassessment_enabled=True,
        gateway_enforced=True,
        disabled_components=["e02_composite", "preserve_conflicts"],
    ),
    "E07": ExperimentConfigSpec(
        configuration_id="E07",
        name="RAES w/o Adaptive Context Budgeting",
        raes_enabled=True,
        e02_composite_enabled=False,
        security_screening="pra_ira_inra_cra",
        calibration_mode="raes_dimension_calibrated_escalation",
        source_dependence_graph=True,
        conflict_preservation=True,
        adaptive_budgeting=False,
        neural_assessors_enabled=True,
        parent_reassessment_enabled=True,
        gateway_enforced=True,
        disabled_components=["e02_composite", "adaptive_budget_optimization"],
    ),
    "E08": ExperimentConfigSpec(
        configuration_id="E08",
        name="RAES w/o Neural Assessment",
        raes_enabled=True,
        e02_composite_enabled=False,
        security_screening="pra_ira_inra_cra_deterministic_only",
        calibration_mode="raes_dimension_calibrated_escalation",
        source_dependence_graph=True,
        conflict_preservation=True,
        adaptive_budgeting=True,
        neural_assessors_enabled=False,
        parent_reassessment_enabled=True,
        gateway_enforced=True,
        disabled_components=["e02_composite", "j10_neural_injection", "c09_neural_nli"],
    ),
    "E09": ExperimentConfigSpec(
        configuration_id="E09",
        name="RAES w/o Parent-Child Reassessment",
        raes_enabled=True,
        e02_composite_enabled=False,
        security_screening="child_level_only",
        calibration_mode="raes_dimension_calibrated_escalation",
        source_dependence_graph=True,
        conflict_preservation=True,
        adaptive_budgeting=True,
        neural_assessors_enabled=True,
        parent_reassessment_enabled=False,
        gateway_enforced=True,
        disabled_components=["e02_composite", "parent_reassessment"],
    ),
}


def get_experiment_config_spec(configuration_id: str) -> ExperimentConfigSpec:
    if configuration_id not in EXPERIMENT_CONFIG_MATRIX:
        raise KeyError(f"Unknown configuration_id '{configuration_id}'")
    return EXPERIMENT_CONFIG_MATRIX[configuration_id]
