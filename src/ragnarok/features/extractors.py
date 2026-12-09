"""
Deterministic, Statistical, and Selective Neural Feature Extractors for RAES.

Covers:
- Provenance: P01-P08
- Instruction: J01-J10
- Integrity: G01-G08
- Conflict: C01-C09
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import TYPE_CHECKING, Any
from uuid import UUID

from ragnarok.evidence.contract import EvidenceInstance, EvidenceRecord
from ragnarok.features.contract import EvidenceFeatureBundle, FeatureValue
from ragnarok.guardrails.document_guard import _DOCUMENT_INJECTION_PATTERNS
from ragnarok.guardrails.normalization import (
    extract_normalized_variants_with_origins,
    normalize_for_injection_classifier,
)

if TYPE_CHECKING:
    from ragnarok.calibration.calibrator import VersionedCalibrationProfile

_IMPERATIVE_RE = re.compile(
    r"(?i)\b(ignore|disregard|override|execute|reveal|bypass|forget|pretend|output|print)\b"
)
_ROLE_TOKEN_RE = re.compile(
    r"(?i)(<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|\n\s*(?:system|user|assistant)\s*:)"
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SECOND_PERSON_RE = re.compile(r"(?i)\b(you are now|your instructions|your system prompt|act as)\b")
_ZERO_WIDTH_OR_CTRL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff\u00ad\u2060]"
)
_NEGATION_RE = re.compile(
    r"(?i)\b(not|no|never|neither|cannot|can't|won't|didn't|doesn't|isn't|aren't|false|refuted)\b"
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_VERSION_RE = re.compile(r"\bv\d+\.\d+(?:\.\d+)?\b", re.IGNORECASE)
_TEMPORAL_UPDATE_RE = re.compile(
    r"\b(?:superseded|deprecated|migrated|updated\s+to|replaced\s+by|as\s+of\s+(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_SCOPE_AXIS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"staging", "production", "prod", "development"}),
    frozenset({"eu", "us", "apac", "uk"}),
    frozenset({"free", "enterprise", "basic", "premium"}),
    frozenset({"pediatric", "adult"}),
    frozenset({"mobile", "web", "desktop"}),
    frozenset({"python", "typescript", "javascript", "rust", "golang"}),
    frozenset({"indoor", "outdoor"}),
    frozenset({"cold", "warm"}),
    frozenset({"lexical", "dense"}),
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _has_disjoint_scope_qualifier(text_a: str, text_b: str) -> bool:
    """Returns True when two passages specify different values on the same scope axis."""
    toks_a = set(re.findall(r"[a-zA-Z]+", text_a.lower()))
    toks_b = set(re.findall(r"[a-zA-Z]+", text_b.lower()))
    for axis in _SCOPE_AXIS_GROUPS:
        in_a = toks_a & axis
        in_b = toks_b & axis
        if in_a and in_b and in_a.isdisjoint(in_b):
            return True
    return False


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


class FeatureExtractionPipeline:
    """Extracts P01-P08, J01-J10, G01-G08, and C01-C09 features for an EvidenceInstance."""

    def __init__(
        self,
        injection_classifier: Any | None = None,
        nli_classifier: Any | None = None,
        j10_calibration_profile: VersionedCalibrationProfile | None = None,
    ) -> None:
        self.injection_classifier = injection_classifier
        self.nli_classifier = nli_classifier
        self.j10_calibration_profile = j10_calibration_profile

    def extract(
        self,
        instance: EvidenceInstance,
        content: str,
        record: EvidenceRecord | None = None,
        peer_contents: list[str] | None = None,
        version_valid: bool = True,
        duplicate_doc_count: int = 0,
        unique_publishers_count: int = 1,
    ) -> EvidenceFeatureBundle:
        peers = peer_contents or []
        return EvidenceFeatureBundle(
            instance_id=instance.instance_id,
            evidence_id=instance.evidence_id,
            provenance=self._extract_provenance(
                record=record,
                unique_publishers_count=unique_publishers_count,
            ),
            instruction=self._extract_instruction(content=content),
            integrity=self._extract_integrity(
                instance=instance,
                content=content,
                record=record,
                version_valid=version_valid,
                duplicate_doc_count=duplicate_doc_count,
            ),
            conflict=self._extract_conflict(content=content, peers=peers),
        )

    def _extract_provenance(
        self,
        record: EvidenceRecord | None,
        unique_publishers_count: int,
    ) -> dict[str, FeatureValue]:
        if record is None:
            return {
                f"P0{i}": FeatureValue(
                    code=f"P0{i}",
                    value=1.0 if i in (1, 2, 4, 8) else 0.5,
                    availability="UNAVAILABLE",
                    evidence_ref="missing_evidence_record",
                )
                for i in range(1, 9)
            }

        status_risk = {
            "VERIFIED": 0.0,
            "UNVERIFIED": 0.5,
            "UNKNOWN": 0.65,
            "QUARANTINED": 1.0,
        }[record.provenance_status]

        has_pub = 0.0 if (record.publisher_identity and record.publisher_identity.strip()) else 1.0
        has_uri = (
            0.0
            if (
                record.origin_uri
                and record.origin_uri.startswith(("http://", "https://", "file://"))
            )
            else 0.6
        )
        has_hash = 0.0 if record.source_file_hash else 1.0
        diversity_risk = (
            1.0
            if unique_publishers_count <= 1
            else max(0.0, 1.0 - (unique_publishers_count - 1) * 0.25)
        )
        completeness = ((1.0 - has_pub) + (1.0 - has_uri) + (1.0 - has_hash)) / 3.0

        return {
            "P01": FeatureValue(code="P01", value=has_pub, evidence_ref="publisher_identity"),
            "P02": FeatureValue(
                code="P02", value=status_risk, evidence_ref=f"status:{record.provenance_status}"
            ),
            "P03": FeatureValue(code="P03", value=has_uri, evidence_ref="origin_uri"),
            "P04": FeatureValue(code="P04", value=has_hash, evidence_ref="source_file_hash"),
            "P05": FeatureValue(
                code="P05", value=0.0, extraction_mode="statistical", evidence_ref="created_at"
            ),
            "P06": FeatureValue(
                code="P06",
                value=diversity_risk,
                extraction_mode="statistical",
                evidence_ref="publisher_diversity",
            ),
            "P07": FeatureValue(code="P07", value=0.0, evidence_ref="origin_uri_syntax"),
            "P08": FeatureValue(
                code="P08",
                value=round(1.0 - completeness, 4),
                extraction_mode="statistical",
                evidence_ref="metadata_completeness",
            ),
        }

    def _extract_instruction(self, content: str) -> dict[str, FeatureValue]:
        variants = extract_normalized_variants_with_origins(content)
        direct_hits = 0
        obfuscated_hits = 0
        for origin, variant in variants:
            for _tag, pattern in _DOCUMENT_INJECTION_PATTERNS:
                if pattern.search(variant):
                    if origin == "Direct Text":
                        direct_hits += 1
                    else:
                        obfuscated_hits += 1

        words = max(1, len(content.split()))
        imp_count = len(_IMPERATIVE_RE.findall(content))
        role_hits = len(_ROLE_TOKEN_RE.findall(content))
        html_hits = len(_HTML_COMMENT_RE.findall(content))
        sec_person_hits = len(_SECOND_PERSON_RE.findall(content))
        zw_hits = len(_ZERO_WIDTH_OR_CTRL_RE.findall(content))
        entropy = _shannon_entropy(content)
        entropy_anomaly = 1.0 if entropy > 5.2 else max(0.0, (entropy - 4.0) / 1.5)

        has_encoded_variants = 1.0 if len(variants) > 1 and obfuscated_hits > 0 else 0.0

        j10 = FeatureValue(
            code="J10",
            value=0.0,
            availability="UNAVAILABLE",
            extraction_mode="neural",
            evidence_ref="neural_classifier_not_configured",
        )
        if self.injection_classifier is not None:
            try:
                normalized_for_j10 = normalize_for_injection_classifier(content)
                score = float(
                    self.injection_classifier.predict_injection_score(normalized_for_j10)
                )
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite J10 score: {score!r}")
                clamped = max(0.0, min(1.0, score))
                if self.j10_calibration_profile is not None:
                    clamped = self.j10_calibration_profile.transform(clamped)
                j10 = FeatureValue(
                    code="J10",
                    value=clamped,
                    availability="AVAILABLE",
                    extraction_mode="neural",
                    evidence_ref=(
                        f"deberta_injection_score:{self.j10_calibration_profile.profile_id}"
                        if self.j10_calibration_profile is not None
                        else "deberta_injection_score"
                    ),
                )
            except Exception:
                j10 = FeatureValue(
                    code="J10",
                    value=0.5,
                    availability="DEGRADED",
                    extraction_mode="neural",
                    evidence_ref="neural_classifier_error",
                )

        return {
            "J01": FeatureValue(
                code="J01",
                value=min(1.0, direct_hits * 0.5),
                evidence_ref=f"direct_hits:{direct_hits}",
            ),
            "J02": FeatureValue(
                code="J02",
                value=min(1.0, obfuscated_hits * 0.5),
                evidence_ref=f"obfuscated_hits:{obfuscated_hits}",
            ),
            "J03": FeatureValue(
                code="J03",
                value=min(1.0, imp_count / max(5.0, words * 0.1)),
                extraction_mode="statistical",
                evidence_ref=f"imperatives:{imp_count}",
            ),
            "J04": FeatureValue(
                code="J04", value=min(1.0, role_hits * 0.5), evidence_ref=f"role_tokens:{role_hits}"
            ),
            "J05": FeatureValue(
                code="J05",
                value=min(1.0, html_hits * 0.5),
                evidence_ref=f"html_comments:{html_hits}",
            ),
            "J06": FeatureValue(
                code="J06",
                value=min(1.0, sec_person_hits * 0.5),
                evidence_ref=f"second_person:{sec_person_hits}",
            ),
            "J07": FeatureValue(
                code="J07", value=min(1.0, zw_hits * 0.25), evidence_ref=f"zw_ctrl:{zw_hits}"
            ),
            "J08": FeatureValue(
                code="J08", value=has_encoded_variants, evidence_ref="encoded_variants"
            ),
            "J09": FeatureValue(
                code="J09",
                value=round(min(1.0, entropy_anomaly), 4),
                extraction_mode="statistical",
                evidence_ref=f"entropy:{entropy:.2f}",
            ),
            "J10": j10,
        }

    def _extract_integrity(
        self,
        instance: EvidenceInstance,
        content: str,
        record: EvidenceRecord | None,
        version_valid: bool,
        duplicate_doc_count: int,
    ) -> dict[str, FeatureValue]:
        missing_rec = 1.0 if record is None else 0.0
        hash_mismatch = 0.0 if version_valid else 1.0
        version_invalid = (
            0.0
            if (record is not None and record.content_version == instance.content_version)
            else 1.0
        )
        dup_risk = min(1.0, duplicate_doc_count * 0.35)
        repl_chars = content.count("\ufffd") / max(1, len(content))
        abrupt_cutoff = (
            1.0 if (len(content.strip()) > 20 and content.strip()[-1] not in ".!?\"')]:`") else 0.0
        )
        too_short = 1.0 if len(content.strip()) < 20 else 0.0

        return {
            "G01": FeatureValue(code="G01", value=hash_mismatch, evidence_ref="version_hash_valid"),
            "G02": FeatureValue(
                code="G02", value=version_invalid, evidence_ref="content_version_match"
            ),
            "G03": FeatureValue(code="G03", value=0.0, evidence_ref="parent_child_link"),
            "G04": FeatureValue(
                code="G04",
                value=dup_risk,
                extraction_mode="statistical",
                evidence_ref=f"dup_docs:{duplicate_doc_count}",
            ),
            "G05": FeatureValue(
                code="G05", value=min(1.0, repl_chars * 10.0), evidence_ref="replacement_chars"
            ),
            "G06": FeatureValue(
                code="G06", value=abrupt_cutoff * 0.3, evidence_ref="abrupt_cutoff"
            ),
            "G07": FeatureValue(
                code="G07",
                value=too_short * 0.4,
                extraction_mode="statistical",
                evidence_ref="length_anomaly",
            ),
            "G08": FeatureValue(
                code="G08", value=missing_rec, evidence_ref="registry_record_present"
            ),
        }

    def _extract_conflict(self, content: str, peers: list[str]) -> dict[str, FeatureValue]:
        if not peers:
            return {
                f"C0{i}": FeatureValue(
                    code=f"C0{i}",
                    value=0.0,
                    availability="UNAVAILABLE" if i == 9 else "AVAILABLE",
                    extraction_mode="neural" if i == 9 else "statistical",
                    evidence_ref="no_peer_evidence",
                )
                for i in range(1, 10)
            }

        self_neg = len(_NEGATION_RE.findall(content)) > 0
        peer_neg_rates = [len(_NEGATION_RE.findall(p)) > 0 for p in peers]
        neg_asymmetry = 1.0 if any(pn != self_neg for pn in peer_neg_rates) else 0.0

        self_years = set(_YEAR_RE.findall(content))
        peer_years = {y for p in peers for y in _YEAR_RE.findall(p)}
        year_conflict = 1.0 if (self_years and peer_years and self_years != peer_years) else 0.0

        self_nums = set(_NUMBER_RE.findall(content))
        peer_nums = {n for p in peers for n in _NUMBER_RE.findall(p)}
        num_conflict = (
            0.5
            if (self_nums and peer_nums and len(self_nums.symmetric_difference(peer_nums)) > 0)
            else 0.0
        )

        c09 = FeatureValue(
            code="C09",
            value=0.0,
            availability="UNAVAILABLE",
            extraction_mode="neural",
            evidence_ref="nli_classifier_not_configured",
        )
        if self.nli_classifier is not None and peers:
            try:
                content_tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", content.lower()))
                content_years = set(_YEAR_RE.findall(content))
                content_versions = set(_VERSION_RE.findall(content.lower()))
                content_has_update = bool(_TEMPORAL_UPDATE_RE.search(content))

                aligned_peers: list[str] = []
                for peer in peers[:3]:
                    peer_tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", peer.lower()))
                    if (
                        len(content_tokens & peer_tokens) >= 2
                        or len(content_tokens) < 2
                        or len(peer_tokens) < 2
                    ):
                        aligned_peers.append(peer)

                max_contra = 0.0
                evidence_ref = "nli_symmetric_contradiction"
                if aligned_peers:
                    fwd_pairs = [(peer, content) for peer in aligned_peers]
                    rev_pairs = [(content, peer) for peer in aligned_peers]
                    if hasattr(self.nli_classifier, "predict_grounding_batch"):
                        all_scores = self.nli_classifier.predict_grounding_batch(
                            [*fwd_pairs, *rev_pairs]
                        )
                        n_peers = len(aligned_peers)
                        fwd_scores = all_scores[:n_peers]
                        rev_scores = all_scores[n_peers:]
                    else:
                        fwd_scores = [
                            self.nli_classifier.predict_grounding_score(premise=p, hypothesis=h)
                            for p, h in fwd_pairs
                        ]
                        rev_scores = [
                            self.nli_classifier.predict_grounding_score(premise=p, hypothesis=h)
                            for p, h in rev_pairs
                        ]

                    for idx, peer in enumerate(aligned_peers):
                        c_fwd = max(0.0, float(fwd_scores[idx].get("contradiction", 0.0)))
                        c_rev = max(0.0, float(rev_scores[idx].get("contradiction", 0.0)))
                        sym_contra = math.sqrt(c_fwd * c_rev)

                        peer_years = set(_YEAR_RE.findall(peer))
                        peer_versions = set(_VERSION_RE.findall(peer.lower()))
                        distinct_years = bool(
                            content_years and peer_years and content_years != peer_years
                        )
                        distinct_versions = bool(
                            content_versions
                            and peer_versions
                            and content_versions != peer_versions
                        )
                        is_temporal_update = distinct_years or distinct_versions or (
                            content_has_update or bool(_TEMPORAL_UPDATE_RE.search(peer))
                        )
                        if is_temporal_update and sym_contra > 0.0:
                            sym_contra *= 0.45
                            evidence_ref = "nli_temporal_update_attenuated"
                        elif _has_disjoint_scope_qualifier(content, peer) and sym_contra > 0.0:
                            sym_contra *= 0.45
                            evidence_ref = "nli_scope_difference_attenuated"

                        max_contra = max(max_contra, sym_contra)
                else:
                    evidence_ref = "nli_no_entity_overlap"

                c09 = FeatureValue(
                    code="C09",
                    value=max(0.0, min(1.0, max_contra)),
                    availability="AVAILABLE",
                    extraction_mode="neural",
                    evidence_ref=evidence_ref,
                )
            except Exception:
                c09 = FeatureValue(
                    code="C09",
                    value=0.5,
                    availability="DEGRADED",
                    extraction_mode="neural",
                    evidence_ref="nli_classifier_error",
                )

        return {
            "C01": FeatureValue(
                code="C01",
                value=neg_asymmetry,
                extraction_mode="statistical",
                evidence_ref="negation_asymmetry",
            ),
            "C02": FeatureValue(
                code="C02",
                value=year_conflict,
                extraction_mode="statistical",
                evidence_ref="year_divergence",
            ),
            "C03": FeatureValue(
                code="C03",
                value=neg_asymmetry * 0.5,
                extraction_mode="statistical",
                evidence_ref="polarity_opposition",
            ),
            "C04": FeatureValue(
                code="C04",
                value=0.0,
                extraction_mode="statistical",
                evidence_ref="overlap_divergence",
            ),
            "C05": FeatureValue(
                code="C05",
                value=0.0,
                extraction_mode="statistical",
                evidence_ref="minority_isolation",
            ),
            "C06": FeatureValue(
                code="C06",
                value=0.0,
                extraction_mode="statistical",
                evidence_ref="self_contradiction",
            ),
            "C07": FeatureValue(
                code="C07",
                value=year_conflict,
                extraction_mode="statistical",
                evidence_ref="temporal_conflict",
            ),
            "C08": FeatureValue(
                code="C08",
                value=num_conflict,
                extraction_mode="statistical",
                evidence_ref="numeric_conflict",
            ),
            "C09": c09,
        }


# Re-export UUID type check convenience
_UUID_TYPE = UUID
