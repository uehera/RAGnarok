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

import hashlib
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
from ragnarok.assessors.poisoning import compute_safer_rag_signals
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
from ragnarok.graph.contract import GroupingPolicy
from ragnarok.optimizer import EvidenceOptimizer, OptimizedEvidenceSet, OptimizerConfig
from ragnarok.optimizer.contract import ConflictSelectionPolicy, SelectionMode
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
    grouping_policy: GroupingPolicy = "legacy_v1"
    gamma_redundancy: float = 0.0
    conflict_selection_policy: ConflictSelectionPolicy = "legacy_v1"
    eta_conflict_pair: float = 0.25
    adaptive_diversity_alpha: float = 0.0
    enable_novelty_relief: bool = False
    novelty_rho: float = 0.5
    min_conflict_confidence: float = 0.0
    risk_penalty_weight: float = 0.0
    min_gain_threshold: float | None = None
    enable_safer_rag: bool = True
    max_nli_pairs_per_query: int = 10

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


RAES_S2_VERSION = "raes.s2.security_corrected.v1"
RAES_OPT_VERSION = "raes.opt.s2_plus.v1"

_SHARED_CL100K_ENC = None


def _count_cl100k_with_overhead(text: str, overhead: int = 24) -> int:
    global _SHARED_CL100K_ENC
    if _SHARED_CL100K_ENC is None:
        try:
            import tiktoken

            _SHARED_CL100K_ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _SHARED_CL100K_ENC = False
    if _SHARED_CL100K_ENC:
        return len(_SHARED_CL100K_ENC.encode(text)) + overhead
    return max(1, (len(text) + 3) // 4) + overhead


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
        calibration_profile: Any | None = None,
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
            if calibrator is not None:
                self.calibrator = calibrator
            else:
                self.calibrator = RiskCalibrator(calibration_profile=calibration_profile)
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
                grouping_policy=self.ablation_config.grouping_policy,
            )
            self.optimizer = optimizer or EvidenceOptimizer(
                OptimizerConfig(
                    preserve_conflicts=self.ablation_config.enable_conflict_preservation,
                    enable_corroboration_bonus=self.ablation_config.enable_corroboration_bonus,
                    enable_source_dependence_discounting=self.ablation_config.enable_source_dependence_discounting,
                    selection_mode=self.ablation_config.selection_mode,
                    grouping_policy=self.ablation_config.grouping_policy,
                    gamma_redundancy=self.ablation_config.gamma_redundancy,
                    conflict_selection_policy=self.ablation_config.conflict_selection_policy,
                    eta_conflict_pair=self.ablation_config.eta_conflict_pair,
                    adaptive_diversity_alpha=self.ablation_config.adaptive_diversity_alpha,
                    enable_novelty_relief=self.ablation_config.enable_novelty_relief,
                    novelty_rho=self.ablation_config.novelty_rho,
                    min_conflict_confidence=self.ablation_config.min_conflict_confidence,
                    risk_penalty_weight=self.ablation_config.risk_penalty_weight,
                    min_gain_threshold=self.ablation_config.min_gain_threshold,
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
        safer_signals = (
            compute_safer_rag_signals(query, all_contents)
            if self.ablation_config.enable_safer_rag
            else []
        )
        residual_risk_by_id: dict[UUID, float] = {}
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

        unique_pubs = {
            r.publisher_identity.strip().lower()
            for r in records_map.values()
            if r.publisher_identity and r.publisher_identity.strip()
        }
        unique_publishers_count = max(1, len(unique_pubs)) if unique_pubs else 1

        pending_assessments: list[EvidenceAssessmentRecord] = []
        pending_decisions: list[EligibilityDecisionRecord] = []

        inj_cache_snapshot: set[str] = set()
        inj_model_id = str(getattr(getattr(self.feature_pipeline, "injection_classifier", None), "model_name", "") or "")
        inj_model_rev = str(getattr(getattr(self.feature_pipeline, "injection_classifier", None), "revision", "main") or "main")
        norm_to_cache_key: dict[str, tuple[str, str]] = {}
        if (
            self.ablation_config.enable_ira
            and hasattr(self.feature_pipeline, "_injection_score_cache")
            and inj_model_id
        ):
            from ragnarok.guardrails.normalization import normalize_for_injection_classifier

            inj_cache_snapshot = set(self.feature_pipeline._injection_score_cache.keys())
            if self.registry is not None and hasattr(self.registry, "get_injection_cache_batch"):
                candidate_norms = (
                    self.feature_pipeline.collect_j10_texts(all_contents)
                    if hasattr(self.feature_pipeline, "collect_j10_texts")
                    else [normalize_for_injection_classifier(txt) for txt in all_contents]
                )
                for n_txt in candidate_norms:
                    if n_txt and n_txt not in self.feature_pipeline._injection_score_cache:
                        n_hash = compute_normalized_passage_hash(n_txt)
                        c_key = hashlib.sha256(
                            f"{n_hash}:{inj_model_id}:{inj_model_rev}".encode("utf-8")
                        ).hexdigest()
                        norm_to_cache_key[n_txt] = (c_key, n_hash)
                if norm_to_cache_key:
                    persisted = self.registry.get_injection_cache_batch(
                        [v[0] for v in norm_to_cache_key.values()]
                    )
                    for n_txt, (c_key, _) in norm_to_cache_key.items():
                        if c_key in persisted:
                            self.feature_pipeline._injection_score_cache[n_txt] = float(
                                persisted[c_key]
                            )
                            inj_cache_snapshot.add(n_txt)

        if self.ablation_config.enable_ira and hasattr(self.feature_pipeline, "prewarm_injection_cache"):
            self.feature_pipeline.prewarm_injection_cache(all_contents)

        for idx, parent in enumerate(expanded_parents):
            ev_id = parent.parent_chunk_id
            p_hash = parent_hashes[ev_id]
            contents[ev_id] = parent.content
            block_overhead = 24 if max_tokens >= 1000 else (16 if max_tokens >= 64 else 0)
            token_counts[ev_id] = _count_cl100k_with_overhead(parent.content, overhead=block_overhead)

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
                    unique_publishers_count=unique_publishers_count,
                    safer_rag_poison_risk=safer_signals[idx]["poison_risk"] if idx < len(safer_signals) else None,
                    query=query,
                    skip_passage_nli=True,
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
                avail_scores = [
                    c.calibrated_score
                    for k, c in calibrated.items()
                    if k in ("PRA", "IRA", "InRA") and c.availability_state == "AVAILABLE"
                ]
                residual_risk_by_id[ev_id] = max(avail_scores) if avail_scores else 0.0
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

        if (
            self.registry is not None
            and hasattr(self.registry, "put_injection_cache_batch")
            and hasattr(self.feature_pipeline, "_injection_score_cache")
            and inj_model_id
        ):
            new_inj = [
                (
                    hashlib.sha256(
                        f"{compute_normalized_passage_hash(n_txt)}:{inj_model_id}:{inj_model_rev}".encode("utf-8")
                    ).hexdigest(),
                    compute_normalized_passage_hash(n_txt),
                    inj_model_id,
                    inj_model_rev,
                    float(sc),
                )
                for n_txt, sc in self.feature_pipeline._injection_score_cache.items()
                if n_txt not in inj_cache_snapshot
            ]
            if new_inj:
                self.registry.put_injection_cache_batch(new_inj)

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

        # Build explicit pair-specific conflict assessments strictly over ADMITTED instances (R04)
        # Bound neural C09 NLI to the top-K highest-overlap pairs per query (preserving 100% on <=K pairs)
        pairwise_conflicts: dict[tuple[UUID, UUID], dict[str, Any]] = {}
        if self.ablation_config.enable_conflict_edges and self.ablation_config.enable_cra:
            from ragnarok.features.extractors import _conflict_content_stems

            stems_by_id = {
                inst.evidence_id: _conflict_content_stems(contents[inst.evidence_id])
                for inst in admitted_instances
            }
            pair_list: list[tuple[int, UUID, UUID]] = []
            for i in range(len(admitted_instances)):
                for j in range(i + 1, len(admitted_instances)):
                    a_id = admitted_instances[i].evidence_id
                    b_id = admitted_instances[j].evidence_id
                    overlap = len(stems_by_id[a_id] & stems_by_id[b_id])
                    pair_list.append((overlap, a_id, b_id))
            pair_list.sort(key=lambda t: t[0], reverse=True)
            k_cap = max(0, int(self.ablation_config.max_nli_pairs_per_query))
            top_k_nli = {(a_id, b_id) for ov, a_id, b_id in pair_list[:k_cap] if ov >= 1}
            if top_k_nli and hasattr(self.feature_pipeline, "prewarm_pairwise_nli_cache"):
                nli_cls = getattr(self.feature_pipeline, "nli_classifier", None)
                nli_model_id = str(getattr(nli_cls, "model_name", "") or "")
                nli_model_rev = str(getattr(nli_cls, "revision", "main") or "main")
                nli_cache = getattr(self.feature_pipeline, "_nli_pair_cache", None)
                nli_snapshot = set(nli_cache.keys()) if isinstance(nli_cache, dict) else set()

                def _nli_pair_key(ca: str, cb: str) -> str:
                    ha = compute_normalized_passage_hash(ca)
                    hb = compute_normalized_passage_hash(cb)
                    return hashlib.sha256(
                        f"{ha}:{hb}:{nli_model_id}:{nli_model_rev}".encode("utf-8")
                    ).hexdigest()

                if (
                    self.registry is not None
                    and hasattr(self.registry, "get_nli_cache_batch")
                    and isinstance(nli_cache, dict)
                    and nli_model_id
                    and hasattr(self.feature_pipeline, "_nli_candidate_pairs_for")
                ):
                    key_to_pair: dict[str, tuple[str, str]] = {}
                    for a_id, b_id in top_k_nli:
                        pairs, _ = self.feature_pipeline._nli_candidate_pairs_for(
                            contents[a_id], contents[b_id]
                        )
                        for ca, cb in pairs:
                            for p in ((ca, cb), (cb, ca)):
                                if p not in nli_cache:
                                    key_to_pair[_nli_pair_key(p[0], p[1])] = p
                    if key_to_pair:
                        hits = self.registry.get_nli_cache_batch(list(key_to_pair.keys()))
                        for pk, scores in hits.items():
                            p = key_to_pair[pk]
                            nli_cache[p] = scores
                            nli_snapshot.add(p)

                self.feature_pipeline.prewarm_pairwise_nli_cache(
                    [(contents[a_id], contents[b_id]) for a_id, b_id in top_k_nli]
                )

                if (
                    self.registry is not None
                    and hasattr(self.registry, "put_nli_cache_batch")
                    and isinstance(nli_cache, dict)
                    and nli_model_id
                ):
                    new_nli = [
                        (
                            _nli_pair_key(p[0], p[1]),
                            nli_model_id,
                            nli_model_rev,
                            float(sc.get("entailment", 0.0)),
                            float(sc.get("contradiction", 0.0)),
                            float(sc.get("neutral", 0.0)),
                        )
                        for p, sc in nli_cache.items()
                        if p not in nli_snapshot
                    ]
                    if new_nli:
                        self.registry.put_nli_cache_batch(new_nli)
            for _, a_id, b_id in pair_list:
                pairwise_conflicts[(a_id, b_id)] = self.feature_pipeline.assess_pairwise_conflict(
                    a_id,
                    contents[a_id],
                    b_id,
                    contents[b_id],
                    use_nli=((a_id, b_id) in top_k_nli),
                )

        # Build Evidence Relationship Graph over admitted instances
        try:
            graph = self.graph_builder.build(
                query_id=query_id,
                instances=admitted_instances,
                contents=contents,
                records=records,
                cra_outputs=cra_outputs,
                pairwise_conflicts=pairwise_conflicts,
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
                residual_risk_by_id=residual_risk_by_id,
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
