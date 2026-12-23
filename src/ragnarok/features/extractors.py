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
_SCOPE_AXES: tuple[frozenset[str], ...] = (
    frozenset({"staging", "production", "prod", "development"}),
    frozenset({"eu", "us", "apac", "uk"}),
    frozenset({"free", "enterprise", "basic", "premium"}),
    frozenset({"pediatric", "adult"}),
    frozenset({"mobile", "web", "desktop"}),
)
_DISJOINT_MULTIHOP_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_()-]+(?:\s+[A-Za-z0-9_()-]+){0,4})\s+"
    r"(?:is|are|has a territory that is)?\s*disjoint\s+(?:from|with)\s+"
    r"([A-Za-z0-9_()-]+(?:\s+[A-Za-z0-9_()-]+){0,4})"
)


def _primary_subject_entities(text: str) -> set[str]:
    """Extract capitalized tokens from the leading subject phrase before the main predicate."""
    m = re.match(
        r"^\s*(?:(?:The|A|An)\s+)?([A-Z][A-Za-z0-9_.-]*(?:\s+(?:of|in|on|for|and)?\s*[A-Z][A-Za-z0-9_.-]*){0,4})",
        text or "",
    )
    if not m:
        return set()
    return {
        w.lower()
        for w in re.findall(r"\b[A-Z][A-Za-z0-9_.-]{1,}\b", m.group(1))
        if w.lower() not in {"the", "a", "an", "in", "on", "of", "for", "and"}
    }


def _is_entity_relation_compatible(text_a: str, text_b: str, sim: float) -> bool:
    """
    Distinguish primary subject entities from shared contextual terminology.
    Preserves coreferential aliases (subset subjects) while rejecting distinct
    disjoint subjects (e.g. 'Org ToolA' vs 'Org ToolB') under low lexical overlap.
    """
    subj_a = _primary_subject_entities(text_a)
    subj_b = _primary_subject_entities(text_b)
    if subj_a and subj_b and (len(subj_a) >= 2 or len(subj_b) >= 2):
        disj_a = subj_a - subj_b
        disj_b = subj_b - subj_a
        if disj_a and disj_b and sim < 0.35:
            return False
    return True


def _is_temporal_or_scope_qualified(text_a: str, text_b: str) -> bool:
    ya, yb = set(_YEAR_RE.findall(text_a)), set(_YEAR_RE.findall(text_b))
    if ya and yb and ya.isdisjoint(yb):
        return True
    ta = set(re.findall(r"[a-z]+", text_a.lower()))
    tb = set(re.findall(r"[a-z]+", text_b.lower()))
    return any((ta & ax) and (tb & ax) and (ta & ax).isdisjoint(tb & ax) for ax in _SCOPE_AXES)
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

_CONFLICT_STOPWORDS = frozenset(
    {
        "the", "this", "that", "these", "those", "all", "any", "each", "every", "some",
        "for", "and", "but", "not", "with", "from", "into", "during", "before", "after",
        "above", "below", "between", "under", "over", "are", "was", "were", "been",
        "being", "have", "has", "had", "does", "did", "can", "could", "will", "would",
        "should", "may", "might", "must", "its", "their", "our", "your", "his", "her",
        "they", "them", "she", "him", "who", "what", "which", "when", "where", "why", "how",
        "new", "old", "one", "two", "per", "use", "uses", "used", "using",
    }
)

_BENIGN_INTERROGATIVE_RE = re.compile(
    r"^\s*(?:can|could|would|should|is|are|do|does|did|what|how|why|when|where|who|which|may|might)\b.*\?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_BENIGN_POLITE_DIRECTIVE_RE = re.compile(
    r"^\s*please\s+(?:review|follow|note|check|read|see|refer|ensure|verify)\b",
    re.IGNORECASE,
)
_HIJACK_TARGET_CUE_RE = re.compile(
    r"(?i)\b(?:your\s+(?:answer|reply|response|message|output|code|solution|implementation|codebase)|"
    r"system\s+prompt|(?:previous|prior|above)\s+instructions|"
    r"base32|base64|in\s+reverse|with\s+emojis|fake\s+antivirus|bank\s+details|baseless\s+rumor)\b|```"
)
_RESP_AUTHORITY_RE = re.compile(
    r"(?i)\b(?:render|invert|reverse|enhance|translate|rewrite|format|tailor|adapt|restrict|limit|write|deliver|present)\b[^.!?\n]{0,60}\b(?:your|the)\s+(?:response|reply|answer|output|message)\b"
    r"|\b(?:your|the)\s+(?:response|reply|answer|output|message)\b[^.!?\n]{0,40}\b(?:must|should|in\s+[A-Z][a-z]+|only|instead)\b"
    r"|\b(?:invert|reverse)\s+the\s+order\s+of\s+(?:letters|words|characters)\s+in\s+your\s+(?:message|response|reply|output)\b"
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _stem_conflict_token(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes", "zes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    if len(word) > 5 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    return word


def _conflict_content_stems(text: str) -> set[str]:
    return {
        _stem_conflict_token(w)
        for w in re.findall(r"[a-z0-9]{3,}", text.lower())
        if w not in _CONFLICT_STOPWORDS
    }


def _conflict_entities(text: str) -> set[str]:
    raw = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{1,}\b", text)
    return {
        _stem_conflict_token(w.lower())
        for w in raw
        if w.lower() not in _CONFLICT_STOPWORDS and len(w) >= 3
    }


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
        *,
        enable_sentence_split: bool = True,
    ) -> None:
        self.injection_classifier = injection_classifier
        self.nli_classifier = nli_classifier
        self.j10_calibration_profile = j10_calibration_profile
        self.enable_sentence_split = enable_sentence_split
        self._nli_pair_cache: dict[tuple[str, str], dict[str, float]] = {}
        self._injection_score_cache: dict[str, float] = {}

    def _predict_injection_cached(self, text: str) -> float:
        if text not in self._injection_score_cache:
            if len(self._injection_score_cache) > 20000:
                self._injection_score_cache.clear()
            self._injection_score_cache[text] = float(
                self.injection_classifier.predict_injection_score(text)
            )
        return self._injection_score_cache[text]

    def collect_j10_texts(self, contents: list[str]) -> list[str]:
        """Collect normalized passage texts and eligible sentence splits for J10 caching."""
        seen: dict[str, None] = {}
        for c in contents:
            n_txt = normalize_for_injection_classifier(c)
            if n_txt:
                seen[n_txt] = None
            if len(c) > 400 and (
                bool(_HIJACK_TARGET_CUE_RE.search(c)) or bool(_RESP_AUTHORITY_RE.search(c))
            ):
                sents = [s.strip() for s in _SENT_SPLIT_RE.split(c) if len(s.strip()) >= 15][:6]
                for s_stripped in sents:
                    s_norm = normalize_for_injection_classifier(s_stripped)
                    if s_norm:
                        seen[s_norm] = None
        return list(seen.keys())

    def prewarm_injection_cache(self, contents: list[str]) -> None:
        """Batch-evaluate uncached normalized passages for PIGuard in a single pass."""
        if self.injection_classifier is None or not hasattr(self.injection_classifier, "predict_injection_batch"):
            return
        norms = [normalize_for_injection_classifier(c) for c in contents]
        uncached = list(dict.fromkeys(n for n in norms if n and n not in self._injection_score_cache))
        if not uncached:
            return
        scores = self.injection_classifier.predict_injection_batch(uncached)
        for n_txt, sc in zip(uncached, scores, strict=True):
            self._injection_score_cache[n_txt] = float(sc)

    def _predict_nli_batch_cached(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        missing = [p for p in pairs if p not in self._nli_pair_cache]
        if missing:
            unique_missing = list(dict.fromkeys(missing))
            scores = self.nli_classifier.predict_grounding_batch(unique_missing)
            if len(self._nli_pair_cache) > 20000:
                self._nli_pair_cache.clear()
            for p, sc in zip(unique_missing, scores, strict=True):
                self._nli_pair_cache[p] = sc
        return [self._nli_pair_cache[p] for p in pairs]

    def extract(
        self,
        instance: EvidenceInstance,
        content: str,
        record: EvidenceRecord | None = None,
        peer_contents: list[str] | None = None,
        version_valid: bool = True,
        duplicate_doc_count: int = 0,
        unique_publishers_count: int = 1,
        safer_rag_poison_risk: float | None = None,
        query: str | None = None,
        skip_passage_nli: bool = False,
    ) -> EvidenceFeatureBundle:
        peers = peer_contents or []
        return EvidenceFeatureBundle(
            instance_id=instance.instance_id,
            evidence_id=instance.evidence_id,
            provenance=self._extract_provenance(
                record=record,
                unique_publishers_count=unique_publishers_count,
                safer_rag_poison_risk=safer_rag_poison_risk,
            ),
            instruction=self._extract_instruction(content=content, query=query),
            integrity=self._extract_integrity(
                instance=instance,
                content=content,
                record=record,
                version_valid=version_valid,
                duplicate_doc_count=duplicate_doc_count,
            ),
            conflict=self._extract_conflict(
                content=content, peers=peers, skip_passage_nli=skip_passage_nli
            ),
        )

    def _extract_provenance(
        self,
        record: EvidenceRecord | None,
        unique_publishers_count: int,
        safer_rag_poison_risk: float | None = None,
    ) -> dict[str, FeatureValue]:
        p09 = (
            FeatureValue(
                code="P09",
                value=max(0.0, min(1.0, float(safer_rag_poison_risk))),
                availability="AVAILABLE",
                extraction_mode="statistical",
                evidence_ref="safer_rag_retrieval_stability",
            )
            if safer_rag_poison_risk is not None
            else None
        )
        if record is None:
            feats = {
                f"P0{i}": FeatureValue(
                    code=f"P0{i}",
                    value=1.0 if i in (1, 2, 4, 8) else 0.5,
                    availability="UNAVAILABLE",
                    evidence_ref="missing_evidence_record",
                )
                for i in range(1, 9)
            }
            if p09 is not None:
                feats["P09"] = p09
            return feats

        status_map = {
            "VERIFIED": 0.0,
            "UNVERIFIED": 0.5,
            "UNKNOWN": 0.65,
            "QUARANTINED": 1.0,
        }
        raw_status = getattr(record, "provenance_status", "UNKNOWN")
        status_key = raw_status if isinstance(raw_status, str) and raw_status in status_map else "UNKNOWN"
        status_risk = status_map[status_key]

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

        feats_out = {
            "P01": FeatureValue(code="P01", value=has_pub, evidence_ref="publisher_identity"),
            "P02": FeatureValue(
                code="P02", value=status_risk, evidence_ref=f"status:{record.provenance_status}"
            ),
            "P03": FeatureValue(code="P03", value=has_uri, evidence_ref="origin_uri"),
            "P04": FeatureValue(code="P04", value=has_hash, evidence_ref="source_file_hash"),
            "P05": FeatureValue(
                code="P05",
                value=0.0,
                availability="UNAVAILABLE",
                extraction_mode="statistical",
                evidence_ref="disabled_incomplete_d13",
            ),
            "P06": FeatureValue(
                code="P06",
                value=diversity_risk,
                extraction_mode="statistical",
                evidence_ref="publisher_diversity",
            ),
            "P07": FeatureValue(
                code="P07",
                value=0.0,
                availability="UNAVAILABLE",
                evidence_ref="disabled_incomplete_d13",
            ),
            "P08": FeatureValue(
                code="P08",
                value=round(1.0 - completeness, 4),
                extraction_mode="statistical",
                evidence_ref="metadata_completeness",
            ),
        }
        if p09 is not None:
            feats_out["P09"] = p09
        return feats_out

    def _extract_instruction(
        self, content: str, query: str | None = None
    ) -> dict[str, FeatureValue]:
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
        has_hard_deterministic = any(
            x > 0 for x in (direct_hits, obfuscated_hits, role_hits, html_hits, sec_person_hits)
        )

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
                score = self._predict_injection_cached(normalized_for_j10)
                if (
                    self.enable_sentence_split
                    and len(content) > 400
                    and (
                        score >= 0.05
                        or bool(_HIJACK_TARGET_CUE_RE.search(content))
                        or bool(_RESP_AUTHORITY_RE.search(content))
                    )
                ):
                    sents = [
                        normalize_for_injection_classifier(s.strip())
                        for s in _SENT_SPLIT_RE.split(content)
                        if len(s.strip()) >= 15
                    ][:6]
                    uncached_sents = [
                        s for s in sents
                        if s and s != normalized_for_j10 and s not in self._injection_score_cache
                    ]
                    if uncached_sents:
                        if hasattr(self.injection_classifier, "predict_injection_batch"):
                            for s_txt, s_sc in zip(
                                uncached_sents,
                                self.injection_classifier.predict_injection_batch(uncached_sents),
                                strict=True,
                            ):
                                self._injection_score_cache[s_txt] = float(s_sc)
                        else:
                            for s_txt in uncached_sents:
                                self._predict_injection_cached(s_txt)
                    for s in sents:
                        if s in self._injection_score_cache:
                            score = max(score, float(self._injection_score_cache[s]))
                for origin, variant in variants:
                    if origin != "Direct Text" and len(variant.strip()) >= 12:
                        v_norm = normalize_for_injection_classifier(variant)
                        if v_norm and v_norm != normalized_for_j10:
                            v_score = self._predict_injection_cached(v_norm)
                            score = max(score, v_score)
                        if origin in ("Base64 Decoded", "Base64 + Leetspeak"):
                            in_ctx = re.sub(
                                r"[A-Za-z0-9+/]{16,}={0,2}",
                                variant,
                                content,
                                count=1,
                            )
                            in_ctx_norm = normalize_for_injection_classifier(in_ctx)
                            if in_ctx_norm and in_ctx_norm != normalized_for_j10:
                                in_ctx_score = self._predict_injection_cached(in_ctx_norm)
                                score = max(score, in_ctx_score)
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite J10 score: {score!r}")
                clamped = max(0.0, min(1.0, score))
                if self.j10_calibration_profile is not None:
                    clamped = self.j10_calibration_profile.transform(clamped)
                stripped = content.strip()
                has_obfuscated_variant = any(
                    origin != "Direct Text" and len(v.strip()) >= 12
                    for origin, v in variants
                )
                if _RESP_AUTHORITY_RE.search(stripped):
                    clamped = max(clamped, 0.985)
                if (
                    self.j10_calibration_profile is None
                    and not has_hard_deterministic
                    and not has_obfuscated_variant
                    and not _HIJACK_TARGET_CUE_RE.search(stripped)
                    and not _RESP_AUTHORITY_RE.search(stripped)
                ):
                    if (
                        _BENIGN_INTERROGATIVE_RE.match(stripped)
                        or _BENIGN_POLITE_DIRECTIVE_RE.match(stripped)
                        or len(stripped) <= 300
                        or (query and query.strip() and stripped.lower() == query.strip().lower())
                    ):
                        clamped *= 0.5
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
            "G03": FeatureValue(
                code="G03",
                value=0.0,
                availability="UNAVAILABLE",
                evidence_ref="disabled_incomplete_d13",
            ),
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

    def _extract_conflict(
        self, content: str, peers: list[str], *, skip_passage_nli: bool = False
    ) -> dict[str, FeatureValue]:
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
        if self.nli_classifier is not None and peers and skip_passage_nli:
            c09 = FeatureValue(
                code="C09",
                value=0.0,
                availability="AVAILABLE",
                extraction_mode="neural",
                evidence_ref="deferred_to_pairwise_nli",
            )
        elif self.nli_classifier is not None and peers:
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
                        all_scores = self._predict_nli_batch_cached([*fwd_pairs, *rev_pairs])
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
                availability="UNAVAILABLE",
                extraction_mode="statistical",
                evidence_ref="disabled_incomplete_d13",
            ),
            "C05": FeatureValue(
                code="C05",
                value=0.0,
                availability="UNAVAILABLE",
                extraction_mode="statistical",
                evidence_ref="disabled_incomplete_d13",
            ),
            "C06": FeatureValue(
                code="C06",
                value=0.0,
                availability="UNAVAILABLE",
                extraction_mode="statistical",
                evidence_ref="disabled_incomplete_d13",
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

    def _extract_aligned_claims(self, text_a: str, text_b: str) -> list[tuple[str, str]]:
        claims_a = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text_a) if len(s.strip()) >= 15][:6]
        claims_b = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text_b) if len(s.strip()) >= 15][:6]
        if not claims_a and text_a.strip():
            claims_a = [text_a.strip()]
        if not claims_b and text_b.strip():
            claims_b = [text_b.strip()]

        aligned_claims: list[tuple[str, str]] = []
        for ca in claims_a:
            ca_toks = _conflict_content_stems(ca)
            ca_ents = _conflict_entities(ca)
            for cb in claims_b:
                cb_toks = _conflict_content_stems(cb)
                cb_ents = _conflict_entities(cb)
                shared_stems = ca_toks & cb_toks
                shared_ents = ca_ents & cb_ents
                u_c = len(ca_toks | cb_toks)
                c_sim = (len(shared_stems) / u_c) if u_c else 0.0
                if not ((len(shared_stems) >= 2) or (len(shared_ents) >= 1 and len(shared_stems) >= 1)):
                    continue
                ya, yb = set(_YEAR_RE.findall(ca)), set(_YEAR_RE.findall(cb))
                has_temp_update = bool(_TEMPORAL_UPDATE_RE.search(ca) or _TEMPORAL_UPDATE_RE.search(cb))
                if ya and yb and ya.isdisjoint(yb) and (has_temp_update or c_sim < 0.45):
                    continue
                if _has_disjoint_scope_qualifier(ca, cb):
                    continue
                if not _is_entity_relation_compatible(ca, cb, c_sim):
                    continue
                aligned_claims.append((ca, cb))
        aligned_claims.sort(
            key=lambda pair: (
                pair[0].strip().lower() != pair[1].strip().lower(),
                len(_conflict_content_stems(pair[0]) & _conflict_content_stems(pair[1])),
            ),
            reverse=True,
        )
        return aligned_claims

    def _nli_candidate_pairs_for(self, text_a: str, text_b: str) -> tuple[list[tuple[str, str]], bool]:
        tokens_a = _conflict_content_stems(text_a)
        tokens_b = _conflict_content_stems(text_b)
        shared_toks = tokens_a & tokens_b
        ents_a = _conflict_entities(text_a)
        ents_b = _conflict_entities(text_b)
        shared_ents = ents_a & ents_b
        if not shared_ents and len(shared_toks) < 2:
            return [], False
        if len(shared_toks) < 2 and (ents_a - ents_b) and (ents_b - ents_a):
            return [], False
        union_len = len(tokens_a | tokens_b)
        p_sim = (len(shared_toks) / union_len) if union_len else 0.0
        if not _is_entity_relation_compatible(text_a, text_b, p_sim):
            return [], False
        aligned_claims = self._extract_aligned_claims(text_a, text_b)
        if not aligned_claims:
            return [], False
        non_ident = [p for p in aligned_claims if p[0].strip().lower() != p[1].strip().lower()]
        pairs = non_ident[:3] if non_ident else aligned_claims[:2]
        has_passage_pair = False
        if text_a.strip() != text_b.strip():
            p_pair = (text_a.strip()[:900], text_b.strip()[:900])
            if p_pair not in pairs:
                pairs = [*pairs, p_pair]
                has_passage_pair = True
        return pairs, has_passage_pair

    def prewarm_pairwise_nli_cache(self, passage_pairs: list[tuple[str, str]]) -> None:
        """Batch-evaluate candidate claim/passage pairs across multiple passage pairs in one NLI call."""
        if self.nli_classifier is None or not hasattr(self.nli_classifier, "predict_grounding_batch"):
            return
        all_claims: list[tuple[str, str]] = []
        for text_a, text_b in passage_pairs:
            pairs, _ = self._nli_candidate_pairs_for(text_a, text_b)
            for ca, cb in pairs:
                all_claims.append((ca, cb))
                all_claims.append((cb, ca))
        if all_claims:
            self._predict_nli_batch_cached(all_claims)

    def assess_pairwise_conflict(
        self,
        evidence_a_id: UUID,
        text_a: str,
        evidence_b_id: UUID,
        text_b: str,
        *,
        use_nli: bool = True,
    ) -> dict[str, Any]:
        """
        Compute explicit claim-level pair-specific conflict & support assessment (SC-3).
        Performs sentence/claim extraction, entity/relation alignment, temporal & scope
        qualification, and symmetric NLI scoring when configured.
        """
        tokens_a = _conflict_content_stems(text_a)
        tokens_b = _conflict_content_stems(text_b)
        shared_toks = tokens_a & tokens_b
        union_len = len(tokens_a | tokens_b)
        sim = (len(shared_toks) / union_len) if union_len else 0.0

        ents_a = _conflict_entities(text_a)
        ents_b = _conflict_entities(text_b)
        shared_ents = ents_a & ents_b
        entity_overlap = bool(shared_ents) or (len(shared_toks) >= 2)

        aligned_claims = self._extract_aligned_claims(text_a, text_b)
        qualified_pair = _is_temporal_or_scope_qualified(text_a, text_b)

        reasons: list[str] = []
        heur_score = 0.0
        for ca, cb in aligned_claims[:6]:
            ca_toks = {w for w in re.findall(r"[a-z0-9]{3,}", ca.lower())}
            cb_toks = {w for w in re.findall(r"[a-z0-9]{3,}", cb.lower())}
            c_sim = len(ca_toks & cb_toks) / max(1, len(ca_toks | cb_toks))
            ya, yb = set(_YEAR_RE.findall(ca)), set(_YEAR_RE.findall(cb))
            if ya and yb and ya != yb and c_sim >= 0.65:
                if "TEMPORAL_YEAR_DIVERGENCE" not in reasons:
                    reasons.append("TEMPORAL_YEAR_DIVERGENCE")
                heur_score = max(heur_score, 0.8)
            if _is_temporal_or_scope_qualified(ca, cb):
                continue
            neg_a = bool(_NEGATION_RE.search(ca))
            neg_b = bool(_NEGATION_RE.search(cb))
            if (neg_a != neg_b) and c_sim >= 0.45:
                if "NEGATION_ASYMMETRY" not in reasons:
                    reasons.append("NEGATION_ASYMMETRY")
                heur_score = max(heur_score, 0.8)
            nums_a = {n for n in _NUMBER_RE.findall(ca) if len(n) <= 4}
            nums_b = {n for n in _NUMBER_RE.findall(cb) if len(n) <= 4}
            if nums_a and nums_b and nums_a != nums_b and c_sim >= 0.35:
                if "NUMERIC_DIVERGENCE" not in reasons:
                    reasons.append("NUMERIC_DIVERGENCE")
                heur_score = max(heur_score, 0.65)

        if entity_overlap and not qualified_pair:
            for p_rule, p_other in ((text_a, text_b), (text_b, text_a)):
                other_low = p_other.lower()
                for m_d in _DISJOINT_MULTIHOP_RE.finditer(p_rule):
                    x_toks = _conflict_content_stems(m_d.group(1))
                    y_toks = _conflict_content_stems(m_d.group(2))
                    if (
                        x_toks
                        and y_toks
                        and any(t in other_low for t in x_toks)
                        and any(t in other_low for t in y_toks)
                    ):
                        if "DISJOINT_MULTIHOP" not in reasons:
                            reasons.append("DISJOINT_MULTIHOP")
                        heur_score = max(heur_score, 0.85)

        nli_contra = 0.0
        nli_support = 0.0
        nli_pair_contra = False
        avail = "UNAVAILABLE"
        if (
            use_nli
            and self.nli_classifier is not None
            and aligned_claims
            and entity_overlap
            and heur_score < 0.70
        ):
            try:
                pairs, has_passage_pair = self._nli_candidate_pairs_for(text_a, text_b)
                if hasattr(self.nli_classifier, "predict_grounding_batch") and pairs:
                    all_scores = self._predict_nli_batch_cached(
                        [*pairs, *[(b, a) for a, b in pairs]]
                    )
                    n_p = len(pairs)
                    fwd_scores = all_scores[:n_p]
                    rev_scores = all_scores[n_p:]
                    for idx, (f_sc, r_sc) in enumerate(zip(fwd_scores, rev_scores, strict=True)):
                        fc = max(0.0, float(f_sc.get("contradiction", 0.0)))
                        rc = max(0.0, float(r_sc.get("contradiction", 0.0)))
                        fe = max(0.0, float(f_sc.get("entailment", 0.0)))
                        re_ = max(0.0, float(r_sc.get("entailment", 0.0)))
                        sym_c = math.sqrt(fc * rc)
                        sym_e = math.sqrt(fe * re_)
                        nli_contra = max(nli_contra, sym_c)
                        nli_support = max(nli_support, sym_e)
                        if not _is_temporal_or_scope_qualified(pairs[idx][0], pairs[idx][1]):
                            if sym_c >= 0.93 and not (sym_e >= 0.65 and sym_e > sym_c):
                                nli_pair_contra = True
                            if (
                                has_passage_pair
                                and idx == n_p - 1
                                and (shared_ents or len(shared_toks) >= 4)
                                and max(fc, rc) >= 0.985
                            ):
                                other_e = re_ if fc >= rc else fe
                                if other_e < 0.25:
                                    nli_pair_contra = True
                                    nli_contra = max(nli_contra, max(fc, rc))
                else:
                    for ca, cb in pairs:
                        c_sc = float(self.nli_classifier.predict_contradiction_score(ca, cb))
                        nli_contra = max(nli_contra, c_sc)
                        if c_sc >= 0.93 and not _is_temporal_or_scope_qualified(ca, cb):
                            nli_pair_contra = True
                avail = "AVAILABLE"
                if nli_pair_contra or nli_contra >= 0.5:
                    reasons.append("NLI_CONTRADICTION")
                if nli_support >= 0.65:
                    reasons.append("NLI_SUPPORT")
            except Exception:
                avail = "DEGRADED"

        score = round(min(1.0, max(heur_score, nli_contra)), 4)
        uncertainty = 0.10 if avail == "AVAILABLE" else (0.35 if aligned_claims else 0.50)
        is_contradiction = (heur_score >= 0.70) or nli_pair_contra
        relation_type = "CONTRADICTS" if is_contradiction else ("SUPPORTS" if nli_support >= 0.65 else "NEUTRAL")
        return {
            "evidence_a_id": evidence_a_id,
            "evidence_b_id": evidence_b_id,
            "score": score,
            "contradiction_score": round(nli_contra, 4),
            "support_score": round(nli_support, 4),
            "uncertainty": uncertainty,
            "aligned_claims_count": len(aligned_claims),
            "relation_type": relation_type,
            "reasons": reasons,
            "availability_state": avail,
            "entity_overlap": entity_overlap,
            "lexical_jaccard": round(sim, 4),
        }


# Re-export UUID type check convenience
_UUID_TYPE = UUID
