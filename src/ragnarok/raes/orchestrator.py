"""
RAES End-to-End Pipeline Orchestrator.

Connects:
1. Parent-child reassessment (FeatureExtraction -> 4 Assessors -> Calibration -> SecurityEligibilityPolicy)
2. Evidence Relationship Graph construction
3. Multi-objective Evidence Optimizer & Sufficiency Gate
4. EvidenceRegistry append-only logging
5. GatewayEvidenceBundle assembly for UniversalGenerationGateway
"""

from __future__ import annotations

from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator

from ragnarok.assessors import (
    AssessorOutput,
    ConflictRiskAssessor,
    InstructionRiskAssessor,
    IntegrityRiskAssessor,
    ProvenanceRiskAssessor,
)
from ragnarok.calibration import CalibratedRisk, RiskCalibrator
from ragnarok.context.contract import AssembledContextPayload, ExpandedParentContext
from ragnarok.context.formatter import ContextFormatter
from ragnarok.evidence.contract import (
    AssessorType,
    EligibilityDecisionRecord,
    EvidenceAssessmentRecord,
    EvidenceInstance,
    EvidenceRecord,
)
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.experiments.isolation import ExperimentConfigSpec
from ragnarok.features import FeatureExtractionPipeline
from ragnarok.gateway.contract import GatewayEvidenceBundle, GatewayEvidenceItem
from ragnarok.graph import EvidenceGraph, EvidenceGraphBuilder
from ragnarok.optimizer import EvidenceOptimizer, OptimizedEvidenceSet, OptimizerConfig
from ragnarok.optimizer.contract import SelectionMode
from ragnarok.policy import EligibilityPolicyConfig, SecurityEligibilityPolicy


class RaesAblationConfig(BaseModel):
    """Explicit experimental toggles for independent RAES component ablations."""

    enable_pra: bool = True
    enable_inra: bool = True
    enable_ira: bool = True
    enable_cra: bool = True
    enable_conflict_edges: bool = True
    enable_source_dependence_graph: bool = True
    enable_corroboration_bonus: bool = True
    enable_source_dependence_discounting: bool = True
    enable_conflict_preservation: bool = True
    adaptive_budgeting: bool = True
    selection_mode: SelectionMode = "adaptive"

    @model_validator(mode="after")
    def _validate_mode_consistency(self) -> RaesAblationConfig:
        if self.adaptive_budgeting and self.selection_mode != "adaptive":
            raise ValueError("adaptive_budgeting=True requires selection_mode='adaptive'")
        if not self.adaptive_budgeting and self.selection_mode == "adaptive":
            raise ValueError("adaptive_budgeting=False cannot use selection_mode='adaptive'")
        return self

    @classmethod
    def from_experiment_spec(cls, spec: ExperimentConfigSpec) -> RaesAblationConfig:
        """Build RaesAblationConfig from a canonical E00-E09 ExperimentConfigSpec."""
        disabled = set(spec.disabled_components)
        return cls(
            enable_pra="pra" not in disabled,
            enable_inra="inra" not in disabled,
            enable_ira="ira" not in disabled,
            enable_cra="cra" not in disabled,
            enable_source_dependence_graph=spec.source_dependence_graph,
            enable_corroboration_bonus=spec.source_dependence_graph,
            enable_source_dependence_discounting=spec.source_dependence_graph,
            enable_conflict_preservation=spec.conflict_preservation,
            adaptive_budgeting=spec.adaptive_budgeting,
            selection_mode="adaptive" if spec.adaptive_budgeting else "top_k_truncation",
        )


class RaesExecutionResult(BaseModel):
    """Complete, decoupled RAES outputs across security, corroboration, and utility."""

    query_id: UUID
    instances: list[EvidenceInstance] = Field(default_factory=list)
    decisions: dict[UUID, EligibilityDecisionRecord] = Field(default_factory=dict)
    graph: EvidenceGraph
    optimized: OptimizedEvidenceSet
    gateway_bundle: GatewayEvidenceBundle
    ablation_config: RaesAblationConfig = Field(default_factory=RaesAblationConfig)


class RaesPipeline:
    """Orchestrates parent-child reassessment, graph construction, and evidence optimization."""

    def __init__(
        self,
        registry: EvidenceRegistry | None = None,
        feature_pipeline: FeatureExtractionPipeline | None = None,
        calibrator: RiskCalibrator | None = None,
        policy: SecurityEligibilityPolicy | None = None,
        graph_builder: EvidenceGraphBuilder | None = None,
        optimizer: EvidenceOptimizer | None = None,
        formatter: ContextFormatter | None = None,
        ablation_config: RaesAblationConfig | None = None,
    ) -> None:
        self.ablation_config = ablation_config or RaesAblationConfig()
        self.registry = registry
        self.feature_pipeline = feature_pipeline or FeatureExtractionPipeline()
        self.calibrator = calibrator or RiskCalibrator()
        if policy is not None:
            self.policy = policy
        elif (
            not self.ablation_config.enable_pra
            or not self.ablation_config.enable_inra
            or not self.ablation_config.enable_ira
        ):
            self.policy = SecurityEligibilityPolicy(
                EligibilityPolicyConfig.for_ablation(
                    disable_pra=not self.ablation_config.enable_pra,
                    disable_inra=not self.ablation_config.enable_inra,
                    disable_ira=not self.ablation_config.enable_ira,
                )
            )
        else:
            self.policy = SecurityEligibilityPolicy(EligibilityPolicyConfig())
        self.graph_builder = graph_builder or EvidenceGraphBuilder(
            enable_source_dependence_graph=self.ablation_config.enable_source_dependence_graph,
            enable_conflict_edges=self.ablation_config.enable_conflict_edges,
        )
        self.optimizer = optimizer or EvidenceOptimizer(
            OptimizerConfig(
                preserve_conflicts=self.ablation_config.enable_conflict_preservation,
                enable_corroboration_bonus=self.ablation_config.enable_corroboration_bonus,
                enable_source_dependence_discounting=self.ablation_config.enable_source_dependence_discounting,
                selection_mode=self.ablation_config.selection_mode,
            )
        )
        self.formatter = formatter or ContextFormatter()

        self.pra = ProvenanceRiskAssessor()
        self.ira = InstructionRiskAssessor()
        self.inra = IntegrityRiskAssessor()
        self.cra = ConflictRiskAssessor()

    def run(
        self,
        query: str,
        expanded_parents: list[ExpandedParentContext],
        max_tokens: int = 4000,
    ) -> RaesExecutionResult:
        query_id = uuid4()
        instances: list[EvidenceInstance] = []
        records: dict[UUID, EvidenceRecord] = {}
        contents: dict[UUID, str] = {}
        token_counts: dict[UUID, int] = {}
        decisions: dict[UUID, EligibilityDecisionRecord] = {}
        cra_outputs: dict[UUID, AssessorOutput] = {}
        admitted_instances: list[EvidenceInstance] = []

        parent_by_id: dict[UUID, ExpandedParentContext] = {
            p.parent_chunk_id: p for p in expanded_parents
        }
        all_contents = [p.content for p in expanded_parents]

        for idx, parent in enumerate(expanded_parents):
            ev_id = parent.parent_chunk_id
            p_hash = compute_normalized_passage_hash(parent.content)
            contents[ev_id] = parent.content
            token_counts[ev_id] = max(1, (len(parent.content) + 3) // 4)

            rec: EvidenceRecord | None = None
            version_valid = True
            if self.registry is not None:
                rec = self.registry.get_record(ev_id)
                if rec is not None:
                    version_valid = self.registry.verify_version(
                        evidence_id=ev_id,
                        content_version=rec.content_version,
                        normalized_passage_hash=p_hash,
                    )
                else:
                    version_valid = False
            else:
                rec = EvidenceRecord(
                    evidence_id=ev_id,
                    document_id=parent.document_id,
                    parent_chunk_id=ev_id,
                    content_version=1,
                    source_file_hash="in_memory",
                    normalized_passage_hash=p_hash,
                    provenance_status="UNKNOWN",
                )

            if rec is not None:
                records[ev_id] = rec

            inst = EvidenceInstance(
                query_id=query_id,
                evidence_id=ev_id,
                content_version=rec.content_version if rec else 1,
                normalized_passage_hash=p_hash,
                retrieval_rank=parent.best_child_rank,
            )
            instances.append(inst)

            peers = [c for j, c in enumerate(all_contents) if j != idx]
            features = self.feature_pipeline.extract(
                instance=inst,
                content=parent.content,
                record=rec,
                peer_contents=peers,
                version_valid=version_valid,
            )

            raw_outputs: dict[AssessorType, AssessorOutput] = {}
            if self.ablation_config.enable_pra:
                raw_outputs["PRA"] = self.pra.assess(features)
            if self.ablation_config.enable_ira:
                raw_outputs["IRA"] = self.ira.assess(features)
            if self.ablation_config.enable_inra:
                raw_outputs["InRA"] = self.inra.assess(features)
            if self.ablation_config.enable_cra:
                raw_outputs["CRA"] = self.cra.assess(features)
                cra_outputs[ev_id] = raw_outputs["CRA"]

            calibrated: dict[AssessorType, CalibratedRisk] = {
                k: self.calibrator.calibrate(v) for k, v in raw_outputs.items()
            }

            if self.registry is not None:
                for a_type, cal in calibrated.items():
                    self.registry.record_assessment(
                        EvidenceAssessmentRecord(
                            instance_id=inst.instance_id,
                            evidence_id=ev_id,
                            assessor_type=a_type,
                            raw_score=cal.raw_score,
                            calibrated_score=cal.calibrated_score,
                            uncertainty=cal.uncertainty,
                            calibration_version=cal.calibration_version,
                            feature_refs=raw_outputs[a_type].feature_refs,
                            availability_state=cal.availability_state,
                        )
                    )

            dec = self.policy.evaluate(
                instance_id=inst.instance_id,
                evidence_id=ev_id,
                content_version=inst.content_version,
                calibrated_risks=calibrated,
            )
            decisions[ev_id] = dec
            if self.registry is not None:
                self.registry.record_decision(dec)

            if dec.state == "ADMITTED":
                admitted_instances.append(inst)

        if self.registry is not None and instances:
            self.registry.create_instances(instances)

        # Build Evidence Relationship Graph over admitted instances
        graph = self.graph_builder.build(
            query_id=query_id,
            instances=admitted_instances,
            contents=contents,
            records=records,
            cra_outputs=cra_outputs,
        )

        # Optimize selection
        self.optimizer.config.max_tokens = max_tokens
        optimized = self.optimizer.select(
            query=query,
            query_id=query_id,
            admitted_instances=admitted_instances,
            contents=contents,
            token_counts=token_counts,
            graph=graph,
        )

        # Record NOT_SELECTED explicitly for admitted-but-unselected items
        inst_by_ev = {inst.evidence_id: inst for inst in admitted_instances}
        for ev_id in optimized.not_selected_evidence_ids:
            inst = inst_by_ev[ev_id]
            not_sel_dec = EligibilityDecisionRecord(
                instance_id=inst.instance_id,
                evidence_id=ev_id,
                content_version=inst.content_version,
                state="NOT_SELECTED",
                reason_codes=["OMITTED_BY_OPTIMIZER_BUDGET_OR_REDUNDANCY"],
                mandatory_assessments_present=True,
            )
            decisions[ev_id] = not_sel_dec
            if self.registry is not None:
                self.registry.record_decision(not_sel_dec)

        selected_parents = [parent_by_id[eid] for eid in optimized.selected_evidence_ids]
        omitted_parents = [
            p
            for p in expanded_parents
            if p.parent_chunk_id not in set(optimized.selected_evidence_ids)
        ]
        selected_token_counts = [token_counts[p.parent_chunk_id] for p in selected_parents]

        assembled: AssembledContextPayload = self.formatter.format(
            selected_parents=selected_parents,
            omitted_parents=omitted_parents,
            max_tokens_budget=max_tokens,
            total_tokens=sum(selected_token_counts),
            token_counts=selected_token_counts,
        )

        gateway_items = [
            GatewayEvidenceItem(
                instance_id=inst_by_ev[eid].instance_id,
                evidence_id=eid,
                content_version=inst_by_ev[eid].content_version,
                normalized_passage_hash=inst_by_ev[eid].normalized_passage_hash,
                admitted=True,
                selected=True,
                version_valid=True,
            )
            for eid in optimized.selected_evidence_ids
        ]
        gateway_bundle = GatewayEvidenceBundle(
            query_id=query_id,
            context_payload=assembled,
            items=gateway_items,
        )

        return RaesExecutionResult(
            query_id=query_id,
            instances=instances,
            decisions=decisions,
            graph=graph,
            optimized=optimized,
            gateway_bundle=gateway_bundle,
            ablation_config=self.ablation_config,
        )
