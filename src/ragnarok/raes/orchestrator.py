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

from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any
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
from ragnarok.core.config import RaesModelConfig, RaesModelRole
from ragnarok.core.exceptions import (
    RaesEnforcementError,
    RaesPolicyFailureError,
    RaesUnavailableError,
)
from ragnarok.core.model_registry import RaesModelRegistry, get_raes_model_registry
from ragnarok.evidence.contract import (
    AssessorType,
    EligibilityDecisionRecord,
    EvidenceAssessmentRecord,
    EvidenceInstance,
    EvidenceRecord,
)
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.features import FeatureExtractionPipeline
from ragnarok.gateway.contract import GatewayEvidenceBundle, GatewayEvidenceItem
from ragnarok.graph import EvidenceGraph, EvidenceGraphBuilder
from ragnarok.optimizer import EvidenceOptimizer, OptimizedEvidenceSet, OptimizerConfig
from ragnarok.optimizer.contract import SelectionMode
from ragnarok.policy import EligibilityPolicyConfig, SecurityEligibilityPolicy

if TYPE_CHECKING:
    from ragnarok.experiments.isolation import ExperimentConfigSpec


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
    assessor_statuses: dict[str, str] = Field(default_factory=dict)
    model_execution_metadata: dict[str, Any] = Field(default_factory=dict)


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
        model_config: RaesModelConfig | None = None,
        model_registry: RaesModelRegistry | None = None,
        async_audit: bool = False,
    ) -> None:
        try:
            self.ablation_config = ablation_config or RaesAblationConfig()
            self.registry = registry
            self.model_config = model_config
            self.model_registry = model_registry
            self.async_audit = async_audit
            self._audit_executor: ThreadPoolExecutor | None = (
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="raes-audit")
                if async_audit
                else None
            )
            self._audit_futures: list[Future[None]] = []
            if feature_pipeline is not None:
                self.feature_pipeline = feature_pipeline
            elif model_config is not None and not model_config.dev_disable_models:
                reg = model_registry or get_raes_model_registry()
                self.model_registry = reg
                j10_adapter = (
                    reg.get_j10_adapter(model_config) if model_config.j10.enabled else None
                )
                c09_adapter = (
                    reg.get_c09_adapter(model_config) if model_config.c09.enabled else None
                )
                self.feature_pipeline = FeatureExtractionPipeline(
                    injection_classifier=j10_adapter,
                    nli_classifier=c09_adapter,
                )
            else:
                self.feature_pipeline = FeatureExtractionPipeline()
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
        except RaesEnforcementError:
            raise
        except Exception as exc:
            raise RaesUnavailableError(
                "Failed to initialize RAES pipeline components.",
                context={"component": "RaesPipeline.__init__", "error_type": type(exc).__name__},
            ) from exc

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
        assessor_statuses: dict[str, str] = {}
        j10_avails: list[str] = []
        c09_avails: list[str] = []

        parent_by_id: dict[UUID, ExpandedParentContext] = {
            p.parent_chunk_id: p for p in expanded_parents
        }
        all_contents = [p.content for p in expanded_parents]
        parent_hashes: dict[UUID, str] = {
            p.parent_chunk_id: compute_normalized_passage_hash(p.content)
            for p in expanded_parents
        }

        records_map: dict[UUID, EvidenceRecord] = {}
        version_valid_map: dict[UUID, bool] = {}
        if self.registry is not None and expanded_parents:
            try:
                if isinstance(self.registry, EvidenceRegistry):
                    records_map = self.registry.get_records_batch(
                        [p.parent_chunk_id for p in expanded_parents]
                    )
                    checks = [
                        (
                            p.parent_chunk_id,
                            records_map[p.parent_chunk_id].content_version,
                            parent_hashes[p.parent_chunk_id],
                        )
                        for p in expanded_parents
                        if p.parent_chunk_id in records_map
                    ]
                    version_valid_map = self.registry.verify_versions_batch(
                        checks, records_map=records_map
                    )
                else:
                    for p in expanded_parents:
                        rec = self.registry.get_record(p.parent_chunk_id)
                        if rec is not None:
                            records_map[p.parent_chunk_id] = rec
                            version_valid_map[p.parent_chunk_id] = bool(
                                self.registry.verify_version(
                                    p.parent_chunk_id,
                                    rec.content_version,
                                    parent_hashes[p.parent_chunk_id],
                                )
                            )
            except RaesEnforcementError:
                raise
            except Exception as exc:
                raise RaesUnavailableError(
                    "Evidence registry lookup failed during RAES execution.",
                    context={
                        "component": "EvidenceRegistry",
                        "error_type": type(exc).__name__,
                    },
                ) from exc

        pending_assessments: list[EvidenceAssessmentRecord] = []
        pending_decisions: list[EligibilityDecisionRecord] = []

        for idx, parent in enumerate(expanded_parents):
            ev_id = parent.parent_chunk_id
            p_hash = parent_hashes[ev_id]
            contents[ev_id] = parent.content
            token_counts[ev_id] = max(1, (len(parent.content) + 3) // 4)

            rec: EvidenceRecord | None = None
            version_valid = True
            if self.registry is not None:
                rec = records_map.get(ev_id)
                version_valid = version_valid_map.get(ev_id, False) if rec is not None else False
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
            try:
                features = self.feature_pipeline.extract(
                    instance=inst,
                    content=parent.content,
                    record=rec,
                    peer_contents=peers,
                    version_valid=version_valid,
                )
                if "J10" in features.instruction:
                    j10_avails.append(features.instruction["J10"].availability)
                if "C09" in features.conflict:
                    c09_avails.append(features.conflict["C09"].availability)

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
                for a_type, cal in calibrated.items():
                    prev = assessor_statuses.get(a_type)
                    if cal.availability_state == "UNAVAILABLE":
                        assessor_statuses[a_type] = "UNAVAILABLE"
                    elif cal.availability_state == "DEGRADED" and prev != "UNAVAILABLE":
                        assessor_statuses[a_type] = "DEGRADED"
                    elif prev is None:
                        assessor_statuses[a_type] = cal.availability_state
            except RaesEnforcementError:
                raise
            except Exception as exc:
                raise RaesUnavailableError(
                    "Mandatory RAES assessment or calibration failed.",
                    context={
                        "component": "RAESAssessment",
                        "evidence_id": str(ev_id),
                        "error_type": type(exc).__name__,
                    },
                ) from exc

            if self.registry is not None:
                for a_type, cal in calibrated.items():
                    pending_assessments.append(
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

            try:
                dec = self.policy.evaluate(
                    instance_id=inst.instance_id,
                    evidence_id=ev_id,
                    content_version=inst.content_version,
                    calibrated_risks=calibrated,
                )
            except RaesEnforcementError:
                raise
            except Exception as exc:
                raise RaesPolicyFailureError(
                    "Security eligibility policy evaluation failed.",
                    context={"evidence_id": str(ev_id), "error_type": type(exc).__name__},
                ) from exc

            decisions[ev_id] = dec
            if self.registry is not None:
                pending_decisions.append(dec)

            if dec.state == "ADMITTED":
                admitted_instances.append(inst)

        if self.registry is not None and (pending_assessments or pending_decisions or instances):
            if self.async_audit and self._audit_executor is not None:
                fut = self._audit_executor.submit(
                    self._persist_audit_batch,
                    pending_assessments,
                    pending_decisions,
                    instances,
                )
                self._audit_futures.append(fut)
            else:
                self._persist_audit_batch(pending_assessments, pending_decisions, instances)

        # Build Evidence Relationship Graph over admitted instances
        try:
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
        except RaesEnforcementError:
            raise
        except Exception as exc:
            raise RaesUnavailableError(
                "RAES graph construction or evidence optimization failed.",
                context={"component": "RAESGraphOptimizer", "error_type": type(exc).__name__},
            ) from exc

        # Record NOT_SELECTED explicitly for admitted-but-unselected items
        inst_by_ev = {inst.evidence_id: inst for inst in admitted_instances}
        not_sel_decisions: list[EligibilityDecisionRecord] = []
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
            not_sel_decisions.append(not_sel_dec)
        if self.registry is not None and not_sel_decisions:
            self.registry.record_decisions_batch(not_sel_decisions)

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
        gateway_bundle = GatewayEvidenceBundle.create_raes_verified(
            query_id=query_id,
            context_payload=assembled,
            items=gateway_items,
        )

        def _agg_avail(vals: list[str]) -> str:
            if "DEGRADED" in vals:
                return "DEGRADED"
            if "AVAILABLE" in vals:
                return "AVAILABLE"
            return "UNAVAILABLE"

        j10_avail = _agg_avail(j10_avails)
        c09_avail = _agg_avail(c09_avails)
        mc = self.model_config
        reg = self.model_registry
        j10_status = reg.get_status(RaesModelRole.J10, mc) if reg is not None else None
        c09_status = reg.get_status(RaesModelRole.C09, mc) if reg is not None else None
        model_execution_metadata: dict[str, Any] = {
            "j10_backend": (
                mc.j10.backend.value
                if mc is not None and not mc.dev_disable_models and mc.j10.enabled
                else "none"
            ),
            "c09_backend": (
                mc.c09.backend.value
                if mc is not None and not mc.dev_disable_models and mc.c09.enabled
                else "none"
            ),
            "j10_availability": j10_avail,
            "c09_availability": c09_avail,
            "j10_readiness_state": (
                j10_status.readiness_state.value if j10_status is not None else "configured"
            ),
            "c09_readiness_state": (
                c09_status.readiness_state.value if c09_status is not None else "configured"
            ),
            "j10_invoked": j10_avail in ("AVAILABLE", "DEGRADED"),
            "c09_invoked": c09_avail in ("AVAILABLE", "DEGRADED"),
            "j10_inference_failed": j10_avail == "DEGRADED",
            "c09_inference_failed": c09_avail == "DEGRADED",
            "production_activation_gate_passed": (
                bool(mc.production_activation_gate_passed) if mc is not None else False
            ),
        }

        return RaesExecutionResult(
            query_id=query_id,
            instances=instances,
            decisions=decisions,
            graph=graph,
            optimized=optimized,
            gateway_bundle=gateway_bundle,
            ablation_config=self.ablation_config,
            assessor_statuses=assessor_statuses,
            model_execution_metadata=model_execution_metadata,
        )

    def _persist_audit_batch(
        self,
        pending_assessments: list[Any],
        pending_decisions: list[Any],
        instances: list[EvidenceInstance],
    ) -> None:
        if self.registry is None:
            return
        if isinstance(self.registry, EvidenceRegistry):
            try:
                self.registry.record_query_audit_batch(
                    assessments=pending_assessments,
                    decisions=pending_decisions,
                    instances=instances,
                )
            except RaesEnforcementError:
                raise
            except Exception as exc:
                raise RaesUnavailableError(
                    "Failed to persist RAES query audit batch to evidence registry.",
                    context={
                        "component": "EvidenceRegistry.record_query_audit_batch",
                        "error_type": type(exc).__name__,
                    },
                ) from exc
            return

        if pending_assessments:
            try:
                self.registry.record_assessments_batch(pending_assessments)
            except RaesEnforcementError:
                raise
            except Exception as exc:
                raise RaesUnavailableError(
                    "Failed to persist RAES assessment to evidence registry.",
                    context={
                        "component": "EvidenceRegistry.record_assessment",
                        "error_type": type(exc).__name__,
                    },
                ) from exc

        if pending_decisions:
            try:
                self.registry.record_decisions_batch(pending_decisions)
            except RaesEnforcementError:
                raise
            except Exception as exc:
                raise RaesUnavailableError(
                    "Failed to persist eligibility decision to evidence registry.",
                    context={
                        "component": "EvidenceRegistry.record_decision",
                        "error_type": type(exc).__name__,
                    },
                ) from exc

        if instances:
            try:
                self.registry.create_instances(instances)
            except RaesEnforcementError:
                raise
            except Exception as exc:
                raise RaesUnavailableError(
                    "Failed to persist evidence instances to evidence registry.",
                    context={
                        "component": "EvidenceRegistry.create_instances",
                        "error_type": type(exc).__name__,
                    },
                ) from exc

    def flush_audit_writes(self, timeout: float | None = 10.0) -> None:
        """Waits for any deferred async audit writes to finish."""
        pending = list(self._audit_futures)
        self._audit_futures.clear()
        for fut in pending:
            fut.result(timeout=timeout)
