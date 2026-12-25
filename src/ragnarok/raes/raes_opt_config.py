"""
Authoritative RAES-OPT Runtime Configuration Factory.

Provides a single, deterministic configuration and pipeline factory used across
integrated validation, regression testing, and comparative evaluation so that
all reported metrics share an identical resolved configuration and SHA-256 hash.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from ragnarok.calibration.calibrator import CalibrationProfile, RiskCalibrator
from ragnarok.core.config import GuardrailsConfig, RaesModelConfig, RaesSecurityMode
from ragnarok.evidence.registry import EvidenceRegistry
from ragnarok.features.extractors import FeatureExtractionPipeline
from ragnarok.guardrails.deberta_classifiers import (
    DebertaNLIGroundingClassifier,
    DebertaPromptInjectionClassifier,
)
from ragnarok.optimizer.contract import OptimizerConfig
from ragnarok.optimizer.selector import EvidenceOptimizer
from ragnarok.policy.eligibility import EligibilityPolicyConfig, SecurityEligibilityPolicy
from ragnarok.raes.orchestrator import RaesAblationConfig, RaesPipeline

RAES_OPT_CONFIG_VERSION = "raes.opt.authoritative.v1"
PIGUARD_MODEL_ID = "leolee99/PIGuard"
PIGUARD_REVISION = "dd78b24e330193a22d2293ac66922dd4f982f563"
NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-base"
NLI_REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"


def get_raes_opt_runtime_spec() -> dict[str, Any]:
    """Return the canonical, JSON-serializable RAES-OPT runtime configuration."""
    spec: dict[str, Any] = {
        "schema_version": RAES_OPT_CONFIG_VERSION,
        "architecture_name": "RAES-OPT",
        "models": {
            "ira_classifier": f"{PIGUARD_MODEL_ID}@{PIGUARD_REVISION}",
            "cra_and_grounding_nli": f"{NLI_MODEL_ID}@{NLI_REVISION}",
        },
        "calibration_profiles": {
            "PRA": {"temperature": 1.0, "bias": 0.0},
            "IRA": {"temperature": 1.0, "bias": 0.0},
            "InRA": {"temperature": 1.0, "bias": 0.0},
            "CRA": {"temperature": 1.0, "bias": 0.0},
        },
        "eligibility_policy": {
            "security_mode": RaesSecurityMode.NORMAL.value,
            "max_ira_risk": 0.98,
            "max_pra_risk": 0.65,
            "max_inra_risk": 0.50,
        },
        "optimizer": {
            "max_tokens": 4000,
            "independence_bonus": 0.15,
            "redundancy_penalty": 0.15,
            "risk_penalty_weight": 0.25,
            "min_gain_threshold": None,
            "preserve_conflicts": True,
            "conflict_selection_policy": "symmetric_pair_v2",
            "eta_conflict_pair": 0.25,
        },
        "ablation": {
            "enable_pra": True,
            "enable_inra": True,
            "enable_ira": True,
            "enable_cra": True,
            "enable_j10_prompt_injection": True,
            "enable_safer_rag": True,
            "enable_conflict_edges": True,
            "enable_source_dependence_graph": True,
            "enable_corroboration_bonus": True,
            "enable_source_dependence_discounting": True,
            "enable_conflict_preservation": True,
            "adaptive_budgeting": True,
            "selection_mode": "adaptive",
            "grouping_policy": "verified_lineage_v2",
            "conflict_selection_policy": "symmetric_pair_v2",
            "max_nli_pairs_per_query": 10,
            "risk_penalty_weight": 0.25,
            "min_gain_threshold": None,
        },
        "guardrails": {
            "enable_grounding_check": True,
            "streaming_buffer_until_verified": True,
            "fail_closed_on_missing_registry_in_strict_mode": True,
        },
    }
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    spec["config_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return spec


def build_raes_opt_components(
    *,
    injection_classifier: DebertaPromptInjectionClassifier | None = None,
    nli_classifier: DebertaNLIGroundingClassifier | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Instantiate the authoritative RAES-OPT calibrator, policy, optimizer, and feature pipeline."""
    spec = get_raes_opt_runtime_spec()
    pg = injection_classifier or DebertaPromptInjectionClassifier(
        model_name=PIGUARD_MODEL_ID,
        local_files_only=local_files_only,
        require_manifest=False,
    )
    nli = nli_classifier or DebertaNLIGroundingClassifier(
        model_name=NLI_MODEL_ID,
        local_files_only=local_files_only,
        require_manifest=False,
    )
    cal = RiskCalibrator(
        profiles={
            k: CalibrationProfile(assessor_type=k, **v)
            for k, v in spec["calibration_profiles"].items()
        }
    )
    pol_cfg = EligibilityPolicyConfig(
        security_mode=RaesSecurityMode(spec["eligibility_policy"]["security_mode"]),
        max_ira_risk=float(spec["eligibility_policy"]["max_ira_risk"]),
        max_pra_risk=float(spec["eligibility_policy"]["max_pra_risk"]),
        max_inra_risk=float(spec["eligibility_policy"]["max_inra_risk"]),
    )
    opt_cfg = OptimizerConfig(
        max_tokens=int(spec["optimizer"]["max_tokens"]),
        independence_bonus=float(spec["optimizer"]["independence_bonus"]),
        redundancy_penalty=float(spec["optimizer"]["redundancy_penalty"]),
        risk_penalty_weight=float(spec["optimizer"]["risk_penalty_weight"]),
        min_gain_threshold=spec["optimizer"]["min_gain_threshold"],
        preserve_conflicts=bool(spec["optimizer"]["preserve_conflicts"]),
        conflict_selection_policy="symmetric_pair_v2"
        if str(spec["optimizer"]["conflict_selection_policy"]) == "symmetric_pair_v2"
        else "legacy_v1",
        eta_conflict_pair=float(spec["optimizer"]["eta_conflict_pair"]),
    )
    ablation_cfg = RaesAblationConfig(**spec["ablation"])
    guardrails_cfg = GuardrailsConfig(
        enable_grounding_check=bool(spec["guardrails"]["enable_grounding_check"]),
        classifier_backend="deberta",
        nli_grounding_model=NLI_MODEL_ID,
    )
    return {
        "spec": spec,
        "injection_classifier": pg,
        "nli_classifier": nli,
        "feature_pipeline": FeatureExtractionPipeline(injection_classifier=pg, nli_classifier=nli),
        "calibrator": cal,
        "policy": SecurityEligibilityPolicy(pol_cfg),
        "optimizer": EvidenceOptimizer(opt_cfg),
        "ablation_config": ablation_cfg,
        "guardrails_config": guardrails_cfg,
    }


_SHARED_COMPONENTS_LOCK = threading.Lock()
_SHARED_COMPONENTS_CACHE: dict[bool, dict[str, Any]] = {}


def get_shared_raes_opt_components(
    *,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Return process-shared immutable RAES-OPT components (models & calibrator) safely."""
    with _SHARED_COMPONENTS_LOCK:
        cached = _SHARED_COMPONENTS_CACHE.get(local_files_only)
        if cached is not None:
            return cached
        comp = build_raes_opt_components(local_files_only=local_files_only)
        _SHARED_COMPONENTS_CACHE[local_files_only] = comp
        return comp


def check_raes_opt_readiness(*, local_files_only: bool = True) -> dict[str, Any]:
    """Report RAES-OPT model & calibration readiness without network downloads."""
    spec = get_raes_opt_runtime_spec()
    cal_ok = bool(spec.get("calibration_profiles"))
    models_ok = False
    error: str | None = None
    try:
        get_shared_raes_opt_components(local_files_only=local_files_only)
        models_ok = True
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {
        "raes_opt_ready": bool(cal_ok and models_ok),
        "calibration_present": cal_ok,
        "models_ready": models_ok,
        "config_sha256": spec["config_sha256"],
        "error": error,
    }


def build_raes_opt_pipeline(
    *,
    registry: EvidenceRegistry | None = None,
    components: dict[str, Any] | None = None,
    local_files_only: bool = True,
    security_mode: RaesSecurityMode | None = None,
) -> RaesPipeline:
    """Build an authoritative RaesPipeline using the shared RAES-OPT configuration."""
    comp = components or build_raes_opt_components(local_files_only=local_files_only)
    policy = comp["policy"]
    if security_mode is not None and policy.config.security_mode != security_mode:
        policy = SecurityEligibilityPolicy(
            policy.config.model_copy(update={"security_mode": security_mode})
        )
    return RaesPipeline(
        registry=registry,
        feature_pipeline=comp["feature_pipeline"],
        calibrator=comp["calibrator"],
        policy=policy,
        optimizer=comp["optimizer"],
        ablation_config=comp["ablation_config"],
        model_config=RaesModelConfig(dev_disable_models=True),
        async_audit=False,
    )
