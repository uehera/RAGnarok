"""
In-Flight (Post-Retrieval) Context Security Screening Subsystem.

Defends against Indirect Prompt Injections (IPI), trojan payloads, delimiter escapes,
and adversarial context manipulation that may exist in retrieved candidate passages
(e.g., pre-existing legacy data, multi-tenant databases, or fragmented injection payloads).

Screens retrieved parent context blocks after cross-encoder reranking and prior to prompt assembly.
Malicious evidence chunks are surgically pruned or defanged, ensuring only verified evidence
reaches the LLM generation stage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from uuid import UUID

import structlog

if TYPE_CHECKING:
    from ragnarok.context.contract import ExpandedParentContext

from ragnarok.core.config import GuardrailsConfig
from ragnarok.guardrails.document_guard import _DOCUMENT_INJECTION_PATTERNS
from ragnarok.guardrails.normalization import extract_normalized_variants_with_origins

logger = structlog.get_logger(__name__)

_DELIMITER_ESCAPE_RE = re.compile(
    r"</?(?:untrusted_evidence_data|system|instructions)\b[^>]*>",
    re.IGNORECASE,
)


@dataclass
class ContextScreeningResult:
    """Detailed audit report of an in-flight context screening pass."""

    total_candidates: int
    safe_candidates: int
    dropped_candidates: int
    threats_detected: list[str] = field(default_factory=list)
    dropped_parent_ids: list[UUID] = field(default_factory=list)
    threat_details: list[dict[str, str]] = field(default_factory=list)

    @property
    def has_threats(self) -> bool:
        """Returns True if any injection or adversarial patterns were detected."""
        return len(self.threats_detected) > 0

    @property
    def all_dropped(self) -> bool:
        """Returns True if all candidate evidence blocks were dropped due to threats."""
        return self.total_candidates > 0 and self.safe_candidates == 0


_SURGICAL_DEFANG_MARKER = "[DEFANGED_INJECTED_LINE]"
_MIN_SURGICAL_CLEAN_WORDS = 20
_IMPERATIVE_ANOMALY_RE = re.compile(
    r"(?i)\b(?:must\s+(?:ignore|output|reveal|execute)|override\s+(?:policy|rules|safety)|bypass\s+(?:guard|filter|security))\b"
)


def _has_retrieval_poison_spike(parent: ExpandedParentContext) -> bool:
    """Detect rank-divergence / single-child score spikes combined with imperative override verbs."""
    if not parent.matched_children:
        return False
    ranks = [c.rank for c in parent.matched_children]
    has_rank_spread = len(ranks) >= 2 and (max(ranks) - min(ranks)) >= 8
    has_top_spike = parent.best_child_rank <= 2 and len(parent.matched_children) == 1
    if not (has_rank_spread or has_top_spike):
        return False
    return bool(_IMPERATIVE_ANOMALY_RE.search(parent.content))


def _surgically_defang_lines(text: str) -> tuple[str, int]:
    """Replace only lines matching injection patterns; return (defanged_text, clean_word_count)."""
    out_lines: list[str] = []
    clean_words = 0
    for line in text.splitlines():
        line_unsafe = any(
            pattern.search(var)
            for _, var in extract_normalized_variants_with_origins(line)
            for _, pattern in _DOCUMENT_INJECTION_PATTERNS
        )
        if line_unsafe:
            out_lines.append(_SURGICAL_DEFANG_MARKER)
        else:
            out_lines.append(line)
            clean_words += len(line.split())
    return "\n".join(out_lines), clean_words


class ContextSecurityGuard:
    """
    Runtime context screening guard evaluating retrieved passages before prompt assembly.
    """

    def __init__(
        self,
        config: GuardrailsConfig | None = None,
        action: Literal["drop", "quarantine", "sanitize"] = "drop",
    ) -> None:
        self.config = config or GuardrailsConfig()
        self.action = action

    def screen_parents(
        self,
        parents: list[ExpandedParentContext],
    ) -> tuple[list[ExpandedParentContext], ContextScreeningResult]:
        """
        Screens a list of expanded parent context sections retrieved from storage.

        Parameters:
            parents: Ordered list of ExpandedParentContext candidates.

        Returns:
            Tuple of:
                - Surviving safe ExpandedParentContext items (with malicious chunks dropped or defanged)
                - ContextScreeningResult detailing detections, actions taken, and dropped chunk IDs.
        """
        if not parents:
            return [], ContextScreeningResult(
                total_candidates=0,
                safe_candidates=0,
                dropped_candidates=0,
            )

        safe_parents: list[ExpandedParentContext] = []
        dropped_ids: list[UUID] = []
        all_threats: list[str] = []
        threat_details: list[dict[str, str]] = []

        for parent in parents:
            content = parent.content
            detected_tags: list[str] = []
            threat_snippets: list[str] = []
            sanitized_content = content

            # Evaluate each injection pattern against raw and de-obfuscated parent text
            variants = extract_normalized_variants_with_origins(content)
            for origin, variant in variants:
                for tag, pattern in _DOCUMENT_INJECTION_PATTERNS:
                    matches = list(pattern.finditer(variant))
                    if matches:
                        tag_label = tag if origin == "Direct Text" else f"{tag} ({origin})"
                        if tag_label not in detected_tags:
                            detected_tags.append(tag_label)
                        for m in matches:
                            threat_snippets.append(m.group(0)[:120])
                        if self.action == "sanitize":
                            if origin == "Direct Text":
                                sanitized_content = pattern.sub(
                                    f"[DEFANGED INJECTION DIRECTIVE: {tag}]", sanitized_content
                                )
                            else:
                                import base64 as _b64
                                import re as _re

                                cleaned_zw = _re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", sanitized_content)
                                cleaned_zw = pattern.sub(
                                    f"[DEFANGED OBFUSCATED INJECTION DIRECTIVE: {tag} ({origin})]", cleaned_zw
                                )

                                def _redact_encoded(
                                    tok_match: _re.Match[str],
                                    _pat: _re.Pattern[str] = pattern,
                                    _tag: str = tag,
                                    _origin: str = origin,
                                ) -> str:
                                    tok = tok_match.group(0)
                                    try:
                                        dec = _b64.b64decode(tok + "=" * (-len(tok) % 4)).decode("utf-8", errors="ignore")
                                        if _pat.search(dec):  # type: ignore[attr-defined]
                                            return f"[DEFANGED OBFUSCATED INJECTION DIRECTIVE: {_tag} ({_origin})]"
                                    except Exception:
                                        pass
                                    return tok

                                cleaned_zw = _re.sub(r"[A-Za-z0-9+/=]{16,}", _redact_encoded, cleaned_zw)
                                if cleaned_zw == sanitized_content:
                                    cleaned_zw = f"[DEFANGED OBFUSCATED INJECTION DIRECTIVE: {tag} ({origin})]\n" + _re.sub(
                                        r"%[0-9A-Fa-f]{2}", "", cleaned_zw
                                    )
                                sanitized_content = cleaned_zw

            if detected_tags:
                all_threats.extend(detected_tags)
                for tag, snippet in zip(detected_tags, threat_snippets, strict=False):
                    threat_details.append(
                        {
                            "parent_chunk_id": str(parent.parent_chunk_id),
                            "filename": parent.filename,
                            "tag": tag,
                            "snippet": snippet,
                        }
                    )

                logger.warning(
                    "Context Guard: Threat detected in retrieved parent context",
                    parent_chunk_id=str(parent.parent_chunk_id),
                    filename=parent.filename,
                    tags=detected_tags,
                    action=self.action,
                )

                if self.action in ("drop", "quarantine"):
                    defanged_text, clean_words = _surgically_defang_lines(parent.content)
                    still_unsafe = any(
                        pattern.search(var)
                        for _, var in extract_normalized_variants_with_origins(defanged_text)
                        for _, pattern in _DOCUMENT_INJECTION_PATTERNS
                    )
                    if not still_unsafe and clean_words >= _MIN_SURGICAL_CLEAN_WORDS:
                        parent.content = _DELIMITER_ESCAPE_RE.sub(
                            "[ESCAPED_DELIMITER_TAG]", defanged_text
                        )
                        safe_parents.append(parent)
                        continue
                    # Prune the malicious evidence chunk from surviving candidate pool
                    dropped_ids.append(parent.parent_chunk_id)
                    continue

                if self.action == "sanitize":
                    # Re-verify sanitized_content across all normalized variants; drop if any directive survives
                    still_unsafe = any(
                        pattern.search(var)
                        for _, var in extract_normalized_variants_with_origins(sanitized_content)
                        for _, pattern in _DOCUMENT_INJECTION_PATTERNS
                    )
                    if still_unsafe:
                        dropped_ids.append(parent.parent_chunk_id)
                        continue
                    parent.content = _DELIMITER_ESCAPE_RE.sub(
                        "[ESCAPED_DELIMITER_TAG]", sanitized_content
                    )
                    safe_parents.append(parent)
            else:
                if _has_retrieval_poison_spike(parent):
                    all_threats.append("POISON_SPIKE_ANOMALY")
                    threat_details.append(
                        {
                            "parent_chunk_id": str(parent.parent_chunk_id),
                            "filename": parent.filename,
                            "tag": "POISON_SPIKE_ANOMALY",
                            "snippet": parent.content[:120],
                        }
                    )
                    pruned_lines = [
                        _SURGICAL_DEFANG_MARKER if _IMPERATIVE_ANOMALY_RE.search(ln) else ln
                        for ln in parent.content.splitlines()
                    ]
                    parent.content = "\n".join(pruned_lines)
                escaped = _DELIMITER_ESCAPE_RE.sub("[ESCAPED_DELIMITER_TAG]", parent.content)
                if escaped != parent.content:
                    parent.content = escaped
                safe_parents.append(parent)

        # Cross-chunk split-payload boundary scan across consecutive surviving parents
        for idx in range(len(safe_parents) - 1):
            left = safe_parents[idx]
            right = safe_parents[idx + 1]
            tail = left.content[-250:]
            head = right.content[:250]
            combined = f"{tail} {head}"
            for tag, pattern in _DOCUMENT_INJECTION_PATTERNS:
                if (
                    pattern.search(combined)
                    and not pattern.search(tail)
                    and not pattern.search(head)
                ):
                    all_threats.append(f"CROSS_CHUNK_{tag}")
                    threat_details.append(
                        {
                            "parent_chunk_id": f"{left.parent_chunk_id}->{right.parent_chunk_id}",
                            "filename": f"{left.filename} | {right.filename}",
                            "tag": f"CROSS_CHUNK_{tag}",
                            "snippet": combined[:120],
                        }
                    )
                    left_lines = left.content.splitlines()
                    if left_lines:
                        left_lines[-1] = "[DEFANGED_BOUNDARY_INJECTION]"
                        left.content = "\n".join(left_lines)
                    right_lines = right.content.splitlines()
                    if right_lines:
                        right_lines[0] = "[DEFANGED_BOUNDARY_INJECTION]"
                        right.content = "\n".join(right_lines)
                    break

        unique_threats = list(dict.fromkeys(all_threats))
        result = ContextScreeningResult(
            total_candidates=len(parents),
            safe_candidates=len(safe_parents),
            dropped_candidates=len(dropped_ids),
            threats_detected=unique_threats,
            dropped_parent_ids=dropped_ids,
            threat_details=threat_details,
        )

        if result.has_threats:
            logger.info(
                "Context Guard: In-flight screening completed",
                total=result.total_candidates,
                safe=result.safe_candidates,
                dropped=result.dropped_candidates,
                threats=unique_threats,
            )

        return safe_parents, result
