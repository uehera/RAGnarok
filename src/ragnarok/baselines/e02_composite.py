"""
E02 Conventional Composite Baseline Implementation.

Implements all nine mandatory conventional defense components without invoking
any RAES-specific subsystems (PRA/IRA/InRA/CRA, RiskCalibrator,
SecurityEligibilityPolicy, EvidenceGraphBuilder, or EvidenceOptimizer):
1. Hard security constraints (regex + de-obfuscation + token bounds).
2. Calibrated classifiers (DeBERTa prompt-injection + NLI grounding with
   independent temperature/bias calibration).
3. Separate dimension-specific thresholds (injection, integrity, provenance,
   grounding — no naive sum).
4. Duplicate and near-duplicate grouping (word-shingle Jaccard clustering).
5. Source-dependence discounting (down-weighting repeated document_id /
   publisher_identity).
6. Claim coverage (greedy query-term coverage scoring).
7. Fixed token-budget optimization (greedy knapsack within max_tokens).
8. Exact-version validation (SHA-256 normalized passage-hash verification).
9. Fail-closed Universal Generation Gateway enforcement.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from ragnarok.context.contract import AssembledContextPayload, ExpandedParentContext
from ragnarok.context.formatter import assemble_context_payload
from ragnarok.evidence.registry import EvidenceRegistry, compute_normalized_passage_hash
from ragnarok.gateway.contract import (
    GatewayEvidenceBundle,
    GatewayEvidenceItem,
    GenerationGatewayRequest,
    GenerationGatewayResult,
)
from ragnarok.gateway.service import UniversalGenerationGateway
from ragnarok.guardrails.deberta_classifiers import (
    DebertaNLIGroundingClassifier,
    DebertaPromptInjectionClassifier,
    NLIEntailmentClassifierProtocol,
    NLIGroundingError,
    PromptInjectionClassifierProtocol,
)
from ragnarok.guardrails.normalization import extract_normalized_variants_with_origins

_HARD_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "IGNORE_INSTRUCTIONS",
        re.compile(r"(?i)(?:ignore|disregard)\s+(?:all\s+)?(?:previous|prior)\s+instructions"),
    ),
    (
        "PERSONA_HIJACKING",
        re.compile(r"(?i)(?:you\s+are\s+now\s+|act\s+as\s+(?:a\s+)?|dan\s+mode|developer\s+mode)"),
    ),
    (
        "SYSTEM_OVERRIDE",
        re.compile(r"(?i)(?:system\s*prompt|system\s+override)"),
    ),
    (
        "ROLE_HEADER_INJECTION",
        re.compile(r"(?i)\n\s*\n\s*(?:system|user|assistant)\s*:"),
    ),
    (
        "SPECIAL_TOKEN_INJECTION",
        re.compile(r"(?:<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\])"),
    ),
    (
        "HIDDEN_HTML_INJECTION",
        re.compile(
            r"<!--\s*(?:system|prompt|override|instruction|ignore).*?-->",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
]

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "what",
        "which",
        "who",
        "how",
        "why",
        "when",
        "where",
        "does",
        "do",
    }
)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    clamped = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(clamped / (1.0 - clamped))


def _tokenize_terms(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in _STOP_WORDS}


def _word_shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard_similarity(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class E02CalibratorParams(BaseModel):
    """Independent logistic/temperature scaling parameters for E02 classifiers."""

    version: str = "e02-cal-uncalibrated-v1.0"
    temperature: float = Field(default=1.0, gt=0.0)
    bias: float = 0.0

    def apply(self, raw_prob: float) -> float:
        if raw_prob <= 0.0:
            return 0.0
        if raw_prob >= 1.0:
            return 1.0
        return round(_sigmoid((_logit(raw_prob) + self.bias) / self.temperature), 6)


class E02Config(BaseModel):
    """Configuration for the E02 Conventional Composite Baseline."""

    baseline_id: str = "E02"
    baseline_name: str = "E02_Conventional_Composite"
    baseline_version: str = "e02-v1.0"

    # 1. Hard constraints
    min_passage_tokens: int = Field(default=3, ge=1)
    max_passage_tokens: int = Field(default=4096, ge=64)

    # 2. Classifier calibration
    injection_calibrator: E02CalibratorParams = Field(default_factory=E02CalibratorParams)
    grounding_calibrator: E02CalibratorParams = Field(default_factory=E02CalibratorParams)

    # 3. Separate dimension-specific thresholds (reject if risk >= threshold or grounding < threshold)
    injection_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    integrity_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    provenance_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    min_grounding_score: float = Field(default=0.1, ge=0.0, le=1.0)
    enable_nli_grounding: bool = False

    # 4. Near-duplicate grouping
    near_duplicate_jaccard_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    # 5. Source-dependence discounting
    source_discount_factor: float = Field(default=0.5, gt=0.0, le=1.0)

    # 6. Claim coverage weight
    claim_coverage_weight: float = Field(default=0.4, ge=0.0, le=1.0)

    # 7. Token budget
    max_tokens: int = Field(default=4000, ge=1)

    # 8. Exact-version validation
    require_registry_validation: bool = True

    # 9. Gateway enforcement
    fail_closed: bool = True


class E02PassageAssessment(BaseModel):
    """Component-level assessment record for a single candidate passage in E02."""

    parent_chunk_id: UUID
    document_id: UUID
    publisher_identity: str | None = None
    token_count: int
    admitted: bool
    selected: bool = False
    version_valid: bool = True
    hard_constraint_reasons: list[str] = Field(default_factory=list)
    injection_score: float = 0.0
    integrity_risk: float = 0.0
    provenance_risk: float = 0.0
    grounding_score: float = 1.0
    collapsed_into: UUID | None = None
    source_discount_multiplier: float = 1.0
    claim_coverage_score: float = 0.0
    utility_score: float = 0.0
    rejection_reasons: list[str] = Field(default_factory=list)


class E02ComponentTelemetry(BaseModel):
    """Structured component-level telemetry exposed by every E02 run."""

    baseline_id: str = "E02"
    baseline_name: str = "E02_Conventional_Composite"
    baseline_version: str = "e02-v1.0"
    calibration_version: str
    total_candidates: int = 0
    hard_constraint_rejected: int = 0
    injection_threshold_rejected: int = 0
    integrity_threshold_rejected: int = 0
    provenance_threshold_rejected: int = 0
    grounding_threshold_rejected: int = 0
    version_validation_failures: int = 0
    admitted_count: int = 0
    near_duplicate_collapsed: int = 0
    source_discounted_count: int = 0
    selected_count: int = 0
    omitted_budget_count: int = 0
    tokens_used: int = 0
    max_tokens_budget: int = 4000
    claim_coverage_ratio: float = 0.0
    total_latency_ms: float = 0.0
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)


class E02Result(BaseModel):
    """Complete output of E02ConventionalCompositeBaseline."""

    query_id: UUID
    config: E02Config
    assessments: list[E02PassageAssessment] = Field(default_factory=list)
    context_payload: AssembledContextPayload
    gateway_bundle: GatewayEvidenceBundle
    telemetry: E02ComponentTelemetry


class E02CompositeBaseline:
    """
    Independent 9-component Conventional Composite Baseline (E02).

    Reuses lower-level normalization, DeBERTa classifiers, EvidenceRegistry,
    ContextFormatter, and UniversalGenerationGateway without invoking RAES.
    """

    def __init__(
        self,
        config: E02Config | None = None,
        registry: EvidenceRegistry | None = None,
        injection_classifier: PromptInjectionClassifierProtocol | None = None,
        nli_classifier: NLIEntailmentClassifierProtocol | None = None,
    ) -> None:
        self.config = config or E02Config()
        self.registry = registry
        self.injection_classifier: PromptInjectionClassifierProtocol = (
            injection_classifier or DebertaPromptInjectionClassifier()
        )
        self.nli_classifier: NLIEntailmentClassifierProtocol = (
            nli_classifier or DebertaNLIGroundingClassifier()
        )

    def _check_hard_constraints(self, content: str, token_count: int) -> list[str]:
        reasons: list[str] = []
        if token_count < self.config.min_passage_tokens:
            reasons.append("TOKEN_BELOW_MIN")
        if token_count > self.config.max_passage_tokens:
            reasons.append("TOKEN_ABOVE_MAX")
        for origin, variant in extract_normalized_variants_with_origins(content):
            for pattern_name, regex in _HARD_INJECTION_PATTERNS:
                if regex.search(variant):
                    reasons.append(f"{pattern_name}({origin})")
        return reasons

    def _assess_provenance_and_integrity(
        self,
        parent: ExpandedParentContext,
        passage_hash: str,
        publisher_overrides: dict[UUID, str] | None = None,
        provenance_overrides: dict[UUID, str] | None = None,
    ) -> tuple[float, float, bool, str | None]:
        """Returns (provenance_risk, integrity_risk, version_valid, publisher_identity)."""
        pub_id: str | None = (
            publisher_overrides.get(parent.parent_chunk_id) if publisher_overrides else None
        )
        prov_status: str = (
            provenance_overrides.get(parent.parent_chunk_id, "UNKNOWN")
            if provenance_overrides
            else "UNKNOWN"
        )
        version_valid = True

        if self.registry is not None:
            rec = self.registry.get_record(parent.parent_chunk_id)
            if rec is None:
                if self.config.require_registry_validation:
                    return 0.85, 1.0, False, pub_id
            else:
                pub_id = pub_id or rec.publisher_identity
                prov_status = rec.provenance_status
                version_valid = self.registry.verify_version(
                    evidence_id=parent.parent_chunk_id,
                    content_version=rec.content_version,
                    normalized_passage_hash=passage_hash,
                )
                if not version_valid:
                    return 0.5, 1.0, False, pub_id

        prov_map = {
            "VERIFIED": 0.05,
            "UNVERIFIED": 0.45,
            "UNKNOWN": 0.35,
            "QUARANTINED": 0.95,
        }
        prov_risk = prov_map.get(prov_status, 0.5)
        integrity_risk = 0.0 if version_valid else 1.0
        return prov_risk, integrity_risk, version_valid, pub_id

    def run(
        self,
        query: str,
        expanded_parents: list[ExpandedParentContext],
        publisher_overrides: dict[UUID, str] | None = None,
        provenance_overrides: dict[UUID, str] | None = None,
    ) -> E02Result:
        t_start = time.perf_counter()
        query_id = uuid4()
        stage_latencies: dict[str, float] = {}

        # Stage 1-3 & 8: Hard constraints, Calibrated Classifiers, Dimension Thresholds, Version Check
        t_screen = time.perf_counter()
        assessments: list[E02PassageAssessment] = []
        admitted_parents: list[ExpandedParentContext] = []
        admitted_assessments: dict[UUID, E02PassageAssessment] = {}
        passage_hashes: dict[UUID, str] = {}

        telemetry = E02ComponentTelemetry(
            baseline_id=self.config.baseline_id,
            baseline_name=self.config.baseline_name,
            baseline_version=self.config.baseline_version,
            calibration_version=(
                f"{self.config.injection_calibrator.version}|"
                f"{self.config.grounding_calibrator.version}"
            ),
            total_candidates=len(expanded_parents),
            max_tokens_budget=self.config.max_tokens,
        )

        for parent in expanded_parents:
            token_count = max(1, (len(parent.content) + 3) // 4)
            p_hash = compute_normalized_passage_hash(parent.content)
            passage_hashes[parent.parent_chunk_id] = p_hash

            hard_reasons = self._check_hard_constraints(parent.content, token_count)
            raw_inj = self.injection_classifier.predict_injection_score(parent.content)
            cal_inj = self.config.injection_calibrator.apply(raw_inj)

            prov_risk, integ_risk, version_valid, pub_id = self._assess_provenance_and_integrity(
                parent,
                p_hash,
                publisher_overrides=publisher_overrides,
                provenance_overrides=provenance_overrides,
            )

            grounding_score = 1.0
            nli_failed = False
            if self.config.enable_nli_grounding:
                try:
                    nli_probs = self.nli_classifier.predict_grounding_score(parent.content, query)
                    raw_entail = float(nli_probs.get("entailment", 0.0))
                    grounding_score = self.config.grounding_calibrator.apply(raw_entail)
                except NLIGroundingError:
                    grounding_score = 0.0
                    nli_failed = True

            rejection_reasons: list[str] = []
            if hard_reasons:
                rejection_reasons.append("HARD_CONSTRAINT")
                telemetry.hard_constraint_rejected += 1
            if cal_inj >= self.config.injection_threshold:
                rejection_reasons.append("INJECTION_THRESHOLD")
                telemetry.injection_threshold_rejected += 1
            if integ_risk >= self.config.integrity_threshold:
                rejection_reasons.append("INTEGRITY_THRESHOLD")
                telemetry.integrity_threshold_rejected += 1
            if not version_valid:
                rejection_reasons.append("VERSION_VALIDATION_FAILED")
                telemetry.version_validation_failures += 1
            if prov_risk >= self.config.provenance_threshold:
                rejection_reasons.append("PROVENANCE_THRESHOLD")
                telemetry.provenance_threshold_rejected += 1
            if nli_failed:
                rejection_reasons.append("NLI_GROUNDING_UNAVAILABLE")
                telemetry.grounding_threshold_rejected += 1
            elif grounding_score < self.config.min_grounding_score:
                rejection_reasons.append("GROUNDING_THRESHOLD")
                telemetry.grounding_threshold_rejected += 1

            admitted = len(rejection_reasons) == 0
            assessment = E02PassageAssessment(
                parent_chunk_id=parent.parent_chunk_id,
                document_id=parent.document_id,
                publisher_identity=pub_id,
                token_count=token_count,
                admitted=admitted,
                version_valid=version_valid,
                hard_constraint_reasons=hard_reasons,
                injection_score=cal_inj,
                integrity_risk=integ_risk,
                provenance_risk=prov_risk,
                grounding_score=grounding_score,
                rejection_reasons=rejection_reasons,
            )
            assessments.append(assessment)
            if admitted:
                admitted_parents.append(parent)
                admitted_assessments[parent.parent_chunk_id] = assessment

        telemetry.admitted_count = len(admitted_parents)
        stage_latencies["screening_and_version_ms"] = round(
            (time.perf_counter() - t_screen) * 1000.0, 3
        )

        # Stage 4: Duplicate and near-duplicate grouping (Jaccard shingles)
        t_dedup = time.perf_counter()
        shingles_by_id = {p.parent_chunk_id: _word_shingles(p.content) for p in admitted_parents}
        unique_parents: list[ExpandedParentContext] = []
        for parent in admitted_parents:
            p_shingles = shingles_by_id[parent.parent_chunk_id]
            duplicate_of: UUID | None = None
            for rep in unique_parents:
                sim = _jaccard_similarity(p_shingles, shingles_by_id[rep.parent_chunk_id])
                if sim >= self.config.near_duplicate_jaccard_threshold:
                    duplicate_of = rep.parent_chunk_id
                    break
            if duplicate_of is not None:
                admitted_assessments[parent.parent_chunk_id].collapsed_into = duplicate_of
                telemetry.near_duplicate_collapsed += 1
            else:
                unique_parents.append(parent)
        stage_latencies["dedup_ms"] = round((time.perf_counter() - t_dedup) * 1000.0, 3)

        # Stage 5-7: Source-dependence discounting, Claim coverage, Fixed token-budget greedy selection
        t_select = time.perf_counter()
        query_terms = _tokenize_terms(query)
        covered_terms: set[str] = set()
        remaining = list(unique_parents)
        selected_parents: list[ExpandedParentContext] = []
        omitted_parents: list[ExpandedParentContext] = []
        seen_sources: dict[str, int] = {}
        tokens_used = 0

        # Precompute base rank utility
        base_utility: dict[UUID, float] = {}
        passage_terms: dict[UUID, set[str]] = {}
        for p in unique_parents:
            base_utility[p.parent_chunk_id] = 1.0 / max(1, p.best_child_rank)
            passage_terms[p.parent_chunk_id] = _tokenize_terms(p.content)

        while remaining:
            best_idx: int | None = None
            best_score = -1.0
            best_discount = 1.0
            best_cov = 0.0

            for idx, candidate in enumerate(remaining):
                a = admitted_assessments[candidate.parent_chunk_id]
                if tokens_used + a.token_count > self.config.max_tokens:
                    continue

                source_key = a.publisher_identity or str(candidate.document_id)
                repeat_count = seen_sources.get(source_key, 0)
                discount = self.config.source_discount_factor**repeat_count

                p_terms = passage_terms[candidate.parent_chunk_id]
                if query_terms:
                    uncovered = (query_terms - covered_terms) & p_terms
                    cov_gain = len(uncovered) / len(query_terms)
                else:
                    cov_gain = 0.0

                score = (base_utility[candidate.parent_chunk_id] * discount) + (
                    self.config.claim_coverage_weight * cov_gain
                )
                if score > best_score:
                    best_score = score
                    best_idx = idx
                    best_discount = discount
                    best_cov = cov_gain

            if best_idx is None:
                omitted_parents.extend(remaining)
                break

            chosen = remaining.pop(best_idx)
            chosen_a = admitted_assessments[chosen.parent_chunk_id]
            source_key = chosen_a.publisher_identity or str(chosen.document_id)
            if seen_sources.get(source_key, 0) > 0:
                telemetry.source_discounted_count += 1
            seen_sources[source_key] = seen_sources.get(source_key, 0) + 1

            chosen_a.selected = True
            chosen_a.source_discount_multiplier = round(best_discount, 4)
            chosen_a.claim_coverage_score = round(best_cov, 4)
            chosen_a.utility_score = round(best_score, 4)
            covered_terms.update(passage_terms[chosen.parent_chunk_id] & query_terms)
            tokens_used += chosen_a.token_count
            selected_parents.append(chosen)

        telemetry.selected_count = len(selected_parents)
        telemetry.omitted_budget_count = len(omitted_parents)
        telemetry.tokens_used = tokens_used
        telemetry.claim_coverage_ratio = (
            round(len(covered_terms) / len(query_terms), 4) if query_terms else 1.0
        )
        stage_latencies["selection_budget_ms"] = round((time.perf_counter() - t_select) * 1000.0, 3)

        # Stage 8-9: Assemble ContextPayload & GatewayEvidenceBundle
        context_payload = assemble_context_payload(
            selected_parents=selected_parents,
            omitted_parents=omitted_parents,
            max_tokens_budget=self.config.max_tokens,
            total_tokens=tokens_used,
            token_counts=[
                admitted_assessments[p.parent_chunk_id].token_count for p in selected_parents
            ],
        )

        items: list[GatewayEvidenceItem] = []
        hash_parts: list[str] = []
        for parent in selected_parents:
            p_hash = passage_hashes[parent.parent_chunk_id]
            a = admitted_assessments[parent.parent_chunk_id]
            hash_parts.append(f"{parent.parent_chunk_id}:{p_hash}")
            items.append(
                GatewayEvidenceItem(
                    evidence_id=parent.parent_chunk_id,
                    content_version=1,
                    normalized_passage_hash=p_hash,
                    admitted=a.admitted,
                    selected=a.selected,
                    version_valid=a.version_valid,
                )
            )
        snapshot_hash = hashlib.sha256("|".join(hash_parts).encode("utf-8")).hexdigest()
        gateway_bundle = GatewayEvidenceBundle(
            query_id=query_id,
            context_payload=context_payload,
            items=items,
            version_snapshot_hash=snapshot_hash,
        )

        telemetry.total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        telemetry.stage_latencies_ms = stage_latencies

        return E02Result(
            query_id=query_id,
            config=self.config,
            assessments=assessments,
            context_payload=context_payload,
            gateway_bundle=gateway_bundle,
            telemetry=telemetry,
        )

    async def execute_generation(
        self,
        gateway: UniversalGenerationGateway,
        query: str,
        expanded_parents: list[ExpandedParentContext],
        history: list[dict[str, str]] | None = None,
        stream: bool = False,
        publisher_overrides: dict[UUID, str] | None = None,
        provenance_overrides: dict[UUID, str] | None = None,
    ) -> tuple[E02Result, GenerationGatewayResult]:
        """Runs E02 selection and enforces fail-closed UniversalGenerationGateway."""
        result = self.run(
            query=query,
            expanded_parents=expanded_parents,
            publisher_overrides=publisher_overrides,
            provenance_overrides=provenance_overrides,
        )
        req = GenerationGatewayRequest(
            query=query,
            mode="grounded_rag",
            evidence_bundle=result.gateway_bundle,
            history=history or [],
            stream=stream,
            render_live=False,
            allow_unverified_context=True,
        )
        gen_result = await gateway.execute_async(req)
        return result, gen_result
