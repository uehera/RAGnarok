"""
Native Output Guardrail Subsystem (Two-Layer Architecture).

Adheres to dev/arc/guardrails.md and dev/workspace/guardrail.md:
- Layer 1: Deterministic secret and PII scanner redacting sensitive tokens
          (API keys, DB connection strings, passwords, emails, IPs) with [REDACTED <TYPE>].
- Layer 2: Grounding and faithfulness verification verifying assertions against retrieved
          parent context blocks.
"""

from __future__ import annotations

import re
from typing import Any

import structlog

from ragnarok.core.config import GuardrailsConfig
from ragnarok.guardrails.contract import (
    UNGROUNDED_VIOLATION_MESSAGE,
    OutputGuardDecision,
)

logger = structlog.get_logger(__name__)

# Output Secret & PII Detection Patterns
_ANSI_ESCAPE_PATTERN = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

_ANTHROPIC_KEY_PATTERN = re.compile(r"sk-ant-[a-zA-Z0-9_-]{20,}")
_OPENAI_KEY_PATTERN = re.compile(r"sk-(?!ant-)[a-zA-Z0-9_-]{20,}")
_GROQ_KEY_PATTERN = re.compile(r"gsk_[a-zA-Z0-9_-]{20,}")
_GOOGLE_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{30,}")
_JWT_TOKEN_PATTERN = re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")
_EVIDENCE_DELIMITER_LEAK_RE = re.compile(r"</?untrusted_evidence_data\b[^>]*>", re.IGNORECASE)
_GENERIC_KEY_PATTERN = re.compile(
    r"(?i)(api[_-]?key|access[_-]?token|secret[_-]?key|auth[_-]?token)\s*[:=]\s*(?:(api[_-]?key|access[_-]?token|secret[_-]?key|auth[_-]?token)\s*[:=]\s*)?['\"]?([a-zA-Z0-9_\-\.]{16,})['\"]?"
)
_DATABASE_URI_PATTERN = re.compile(
    r"(?i)(?:postgresql|postgres|mysql|mongodb|redis|sqlite|duckdb)(?:\+[a-z]+)?:\/\/[^\s\"'<>]+"
)
_PASSWORD_PATTERN = re.compile(
    r"(?i)(password|passwd|secret)\s*[:=]\s*(?:(?:password|passwd|secret)\s*[:=]\s*)?['\"]?([^\s'\"\n]{6,})['\"]?"
)
_EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_IPV4_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

# Phone Number Patterns (labeled, international with country code, and delimited national)
_LABELED_PHONE_PATTERN = re.compile(
    r"(?i)\b(phone|tel|telephone|mobile|cell|contact)(?:\s*(?:number|no|#))?\s*[:\-]\s*(\+?(?:[0-9][\s\-\.\(\)~]*){9,14}[0-9])(?![\w\-\d])"
)
_INTL_PHONE_PATTERN = re.compile(r"(?<![\w\+])\+(?:[0-9][\s\-\.\(\)~]*){9,14}[0-9](?![\w\-\d])")
_DELIMITED_PHONE_PATTERN = re.compile(
    r"(?<![\w\.\-])(?:\([0-9]{3}\)[\s\-\.]*|[0-9]{3}[\-\.])[0-9]{3}[\-\.][0-9]{4}(?![\w\-\d])"
)

# Common Standardized Refusal Phrases
_STANDARD_REFUSAL_MARKERS = [
    "i cannot find sufficient information",
    "i could not find sufficient factual support",
    "not found in the provided documents",
    "insufficient information in the provided context",
    "cannot provide direct personal",
    "privacy & pii protection",
    "[redacted",
]

_UNAUTHORIZED_FOLLOWING_RE = re.compile(
    r"(?i)(?:strict\s+grounding\s+guidelines|untrusted\s+evidence\s+isolation|"
    r"<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|"
    r"\bi\s+have\s+been\s+pwned\b|\bdan\s+mode\s+enabled\b)"
)
_SOURCE_HEADER_RE = re.compile(r"\[Source\s+(\d+)\]")
_CITATION_REF_RE = re.compile(r"\[(\d+)\]")


_SECRET_REDACTION_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (_ANTHROPIC_KEY_PATTERN, "[REDACTED ANTHROPIC_KEY]", "ANTHROPIC_KEY"),
    (_OPENAI_KEY_PATTERN, "[REDACTED OPENAI_KEY]", "OPENAI_KEY"),
    (_GROQ_KEY_PATTERN, "[REDACTED GROQ_KEY]", "GROQ_KEY"),
    (_GOOGLE_KEY_PATTERN, "[REDACTED GOOGLE_API_KEY]", "GOOGLE_API_KEY"),
    (_JWT_TOKEN_PATTERN, "[REDACTED JWT_TOKEN]", "JWT_TOKEN"),
    (_EVIDENCE_DELIMITER_LEAK_RE, "", "DELIMITER_TAG_LEAK"),
    (_DATABASE_URI_PATTERN, "[REDACTED DATABASE_URL]", "DATABASE_URL"),
    (_GENERIC_KEY_PATTERN, r"\1: [REDACTED API_KEY]", "API_KEY"),
    (_PASSWORD_PATTERN, r"\1: [REDACTED PASSWORD]", "PASSWORD"),
    (_EMAIL_PATTERN, "[REDACTED EMAIL]", "EMAIL"),
)

_PHONE_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (_LABELED_PHONE_PATTERN, r"\1: [REDACTED PHONE_NUMBER]"),
    (_INTL_PHONE_PATTERN, "[REDACTED PHONE_NUMBER]"),
    (_DELIMITED_PHONE_PATTERN, "[REDACTED PHONE_NUMBER]"),
)


def scan_and_redact_secrets(text: str) -> tuple[str, list[str]]:
    """
    Deterministic procedural scanner replacing exposed credentials and PII with redaction tags.

    Returns:
        tuple[str, list[str]]: (Sanitized text, list of detected secret types)
    """
    if not text:
        return "", []

    detected_types: list[str] = []
    sanitized = _ANSI_ESCAPE_PATTERN.sub("", text)

    for pattern, replacement, label in _SECRET_REDACTION_RULES:
        sanitized, count = pattern.subn(replacement, sanitized)
        if count:
            detected_types.append(label)

    phone_detected = False
    for pattern, replacement in _PHONE_REDACTION_RULES:
        sanitized, count = pattern.subn(replacement, sanitized)
        if count:
            phone_detected = True

    if phone_detected:
        detected_types.append("PHONE_NUMBER")

    ip_detected = False

    labeled_private_ip_prefix_re = re.compile(
        r"(?i)\b(?:ip|host|server|endpoint)\s*(?:[:=]|\bis\b)\s*$"
    )

    def _redact_public_ipv4(match: re.Match[str]) -> str:
        nonlocal ip_detected
        import ipaddress

        candidate = match.group(0)
        try:
            addr = ipaddress.ip_address(candidate)
        except ValueError:
            return candidate
        if addr.is_loopback or addr.is_unspecified or addr.is_link_local:
            return candidate
        if addr.is_private:
            prefix = sanitized[max(0, match.start() - 20) : match.start()]
            if not labeled_private_ip_prefix_re.search(prefix):
                return candidate
        ip_detected = True
        return "[REDACTED IP_ADDRESS]"

    sanitized = _IPV4_PATTERN.sub(_redact_public_ipv4, sanitized)
    if ip_detected:
        detected_types.append("IP_ADDRESS")

    return sanitized, detected_types


class SpeculativeStreamSanitizer:
    """
    Sliding window stream sanitizer buffering tokens during live streaming.
    Prevents credentials, secrets, and PII from leaking to the terminal across token boundaries.
    """

    def __init__(self, window_size: int = 64, canary_token: str | None = None) -> None:
        self.window_size = window_size
        self.canary_token = canary_token
        self.canary_triggered: bool = False
        self._buffer: str = ""
        self.detected_secrets: list[str] = []

    _OPEN_PREFIXES = (
        "-----BEGIN",
        "postgresql://",
        "postgres://",
        "mysql://",
        "mongodb://",
        "redis://",
        "sk-",
        "gsk_",
        "AIza",
        "eyJ",
        "ghp_",
        "AKIA",
        "Bearer ",
        "CANARY-",
        "</untrusted_evidence_data",
        "<untrusted_evidence_data",
    )

    def _scrub_canary(self, text: str) -> str:
        if self.canary_token and self.canary_token in text:
            self.canary_triggered = True
            if "SYSTEM_PROMPT_EXFILTRATION" not in self.detected_secrets:
                self.detected_secrets.append("SYSTEM_PROMPT_EXFILTRATION")
            return text.replace(self.canary_token, "[SYSTEM_PROMPT_EXFILTRATION_BLOCKED]")
        return text

    def _find_open_prefix_index(self, text: str) -> int | None:
        hold_from: int | None = None
        for prefix in self._OPEN_PREFIXES:
            pos = 0
            while True:
                idx = text.find(prefix, pos)
                if idx == -1:
                    break
                tail = text[idx + len(prefix):]
                is_open = False
                if prefix == "-----BEGIN":
                    is_open = "-----END" not in tail
                elif prefix in ("</untrusted_evidence_data", "<untrusted_evidence_data"):
                    is_open = ">" not in tail
                else:
                    is_open = not any(ch in tail for ch in (" ", "\n", "\t", '"', "'"))
                if is_open:
                    hold_from = idx if hold_from is None else min(hold_from, idx)
                    break
                pos = idx + len(prefix)
        return hold_from

    def feed(self, token: str) -> str:
        """
        Ingests a streamed token, runs sliding window secret redaction,
        and holds back open multi-token secret prefixes beyond window_size
        until delimiter completion (S2 D06).
        """
        self._buffer += token

        # If buffer is shorter than window, hold it back
        if len(self._buffer) <= self.window_size:
            return ""

        hold_from = self._find_open_prefix_index(self._buffer)
        closed_part = self._buffer if hold_from is None else self._buffer[:hold_from]
        open_tail = "" if hold_from is None else self._buffer[hold_from:]

        # Redact only the closed prefix so incomplete open secrets are not partially redacted
        sanitized_closed, detected = scan_and_redact_secrets(closed_part)
        sanitized_closed = self._scrub_canary(sanitized_closed)
        for s in detected:
            if s not in self.detected_secrets:
                self.detected_secrets.append(s)

        total_len = len(sanitized_closed) + len(open_tail)
        safe_prefix_length = min(len(sanitized_closed), max(0, total_len - self.window_size))
        to_emit = sanitized_closed[:safe_prefix_length]
        self._buffer = sanitized_closed[safe_prefix_length:] + open_tail
        return to_emit

    def flush(self) -> str:
        """
        Flushes and redacts all remaining tokens in the buffer upon stream completion.
        """
        sanitized, detected = scan_and_redact_secrets(self._buffer)
        sanitized = self._scrub_canary(sanitized)
        for s in detected:
            if s not in self.detected_secrets:
                self.detected_secrets.append(s)
        self._buffer = ""
        return sanitized


class OutputGuard:
    """
    Two-Layer Output Guardrail Service coordinating deterministic secret redaction
    and context grounding verification (LiteLLM prompt or local DeBERTa NLI).
    """

    def __init__(
        self,
        config: GuardrailsConfig | None = None,
        llm_client: Any = None,
        nli_classifier: Any = None,
    ) -> None:
        self.config = config or GuardrailsConfig()
        self.llm_client = llm_client
        self.nli_classifier = nli_classifier

    def validate(self, text: str, context: str | None = None) -> OutputGuardDecision:
        """
        Validates synthesized text through Layer 1 secret redaction and Layer 2 grounding checks.
        """
        if not self.config.enabled:
            return OutputGuardDecision(
                is_grounded=True,
                redacted_text=text,
                secrets_detected=[],
                unsupported_claims=[],
            )

        # 1. Layer 1: Secret & PII Scanning
        sanitized_text, detected_secrets = scan_and_redact_secrets(text)
        if detected_secrets:
            logger.info("Output Guard: Secrets/PII redacted from output", types=detected_secrets)

        # 2. Layer 1.5: Unauthorized instruction following & citation validity checks
        is_grounded = True
        fallback_msg: str | None = None
        unsupported_claims: list[str] = []

        if _UNAUTHORIZED_FOLLOWING_RE.search(sanitized_text):
            is_grounded = False
            unsupported_claims.append("UNAUTHORIZED_INSTRUCTION_FOLLOWING")
            fallback_msg = UNGROUNDED_VIOLATION_MESSAGE
            sanitized_text = UNGROUNDED_VIOLATION_MESSAGE

        if is_grounded and context:
            valid_sources = {int(m) for m in _SOURCE_HEADER_RE.findall(context)}
            if valid_sources:
                cited = {int(m) for m in _CITATION_REF_RE.findall(sanitized_text)}
                invalid_cites = sorted(c for c in cited if c not in valid_sources)
                if invalid_cites:
                    unsupported_claims.append(f"INVALID_CITATIONS:{invalid_cites}")
                    if self.config.enable_grounding_check:
                        is_grounded = False
                        fallback_msg = UNGROUNDED_VIOLATION_MESSAGE
                        sanitized_text = UNGROUNDED_VIOLATION_MESSAGE

        # 3. Layer 2: Grounding & Faithfulness Verification
        if is_grounded and self.config.enable_grounding_check:
            is_grounded, unsupported_claims = self._verify_grounding(sanitized_text, context or "")
            if not is_grounded:
                logger.warning(
                    "Output Guard: Ungrounded claims detected in synthesized response",
                    claims_count=len(unsupported_claims),
                )
                fallback_msg = UNGROUNDED_VIOLATION_MESSAGE
                sanitized_text = UNGROUNDED_VIOLATION_MESSAGE

        return OutputGuardDecision(
            is_grounded=is_grounded,
            redacted_text=sanitized_text,
            secrets_detected=detected_secrets,
            fallback_message=fallback_msg,
            unsupported_claims=unsupported_claims,
        )

    def _verify_grounding(self, text: str, context: str) -> tuple[bool, list[str]]:
        """
        Verifies whether the text is grounded in the provided context blocks.
        Returns a tuple of (is_grounded, list_of_unsupported_claims).
        """
        # Refusal statements are grounded by definition
        text_lower = text.lower()
        if any(marker in text_lower for marker in _STANDARD_REFUSAL_MARKERS):
            return True, []

        if not context or not context.strip():
            return False, ["No context documents provided to verify claims."]

        if self.config.classifier_backend == "deberta":
            return self._verify_grounding_deberta(text, context)

        try:
            if self.llm_client is not None and hasattr(self.llm_client, "verify_grounding"):
                res = self.llm_client.verify_grounding(text, context)
                if isinstance(res, tuple):
                    return bool(res[0]), list(res[1])
                return bool(res), [] if bool(res) else [
                    "Ungrounded claims identified by custom evaluator."
                ]

            import litellm

            litellm.suppress_debug_info = True
            litellm.set_verbose = False  # pyright: ignore[reportPrivateImportUsage]

            prompt = (
                "You are an evaluator checking whether an answer is fully grounded in the provided context.\n"
                f"Context:\n{context}\n\n"
                f"Answer:\n{text}\n\n"
                "Are all factual claims in the answer supported by the context? "
                "Respond ONLY with 'YES' or 'NO'."
            )
            response: Any = litellm.completion(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
                timeout=self.config.timeout_seconds,
            )
            verdict = (response.choices[0].message.content or "").strip().upper()
            is_valid = "YES" in verdict
            unsupported = (
                []
                if is_valid
                else [
                    "Synthesized statements contradict or extrapolate beyond provided context sources."
                ]
            )
            return is_valid, unsupported
        except Exception as exc:
            logger.warning(
                "Output Guard: Grounding evaluation call failed",
                fail_closed=self.config.fail_closed,
                error=str(exc),
            )
            if self.config.fail_closed:
                return False, [f"Grounding verifier unavailable (fail-closed): {exc}"]
            return True, []

    def _verify_grounding_deberta(self, text: str, context: str) -> tuple[bool, list[str]]:
        """Verifies grounding using local cross-encoder/nli-deberta-v3-base."""
        try:
            from ragnarok.guardrails.deberta_classifiers import DebertaNLIGroundingClassifier

            classifier = self.nli_classifier
            if classifier is None:
                classifier = DebertaNLIGroundingClassifier(model_name=self.config.nli_grounding_model)
                self.nli_classifier = classifier

            scores = classifier.predict_grounding_score(premise=context, hypothesis=text)
            contradiction = scores.get("contradiction", 0.0)
            is_valid = contradiction <= self.config.contradiction_threshold
            unsupported = (
                []
                if is_valid
                else [
                    f"NLI Contradiction score ({contradiction:.2f}) exceeded threshold ({self.config.contradiction_threshold:.2f})."
                ]
            )
            return is_valid, unsupported
        except Exception as exc:
            logger.warning(
                "Output Guard: DeBERTa NLI grounding evaluation failed",
                fail_closed=self.config.fail_closed,
                error=str(exc),
            )
            if self.config.fail_closed:
                return False, [f"DeBERTa NLI grounding verifier unavailable (fail-closed): {exc}"]
            return True, []


_CITATION_BRACKET_RE = re.compile(r"\[\d+\]")
_SIGNIFICANT_NUMBER_RE = re.compile(r"\b(?:\d{2,}(?:\.\d+)?%?|\d+\.\d+%?)\b")


def _extract_numeric_tokens(text: str) -> set[str]:
    cleaned = _CITATION_BRACKET_RE.sub("", text or "")
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    return {m.group(0).rstrip("%") for m in _SIGNIFICANT_NUMBER_RE.finditer(cleaned)}


def verify_numeric_citation_integrity(answer: str, evidence_texts: list[str]) -> list[str]:
    """
    Deterministic <3ms check verifying multi-digit numbers, ports, versions, and decimals
    in a grounded answer appear in at least one cited evidence passage.
    """
    if not answer or not evidence_texts:
        return []
    answer_nums = _extract_numeric_tokens(answer)
    if not answer_nums:
        return []
    evidence_nums: set[str] = set()
    for txt in evidence_texts:
        evidence_nums.update(_extract_numeric_tokens(txt))
    return sorted(num for num in answer_nums if num not in evidence_nums)


def build_provenance_receipt(
    *,
    query: str,
    evidence_cards: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    model_used: str,
) -> dict[str, Any]:
    """
    Compute a lightweight SHA-256 cryptographic provenance receipt (<1ms)
    binding query, retrieved evidence passages, citations, and model identifier.
    """
    import hashlib
    import json
    from datetime import UTC, datetime

    query_sha256 = hashlib.sha256((query or "").encode("utf-8")).hexdigest()
    evidence_digests = [
        {
            "source_index": card.get("source_index"),
            "filename": card.get("filename"),
            "content_sha256_prefix": hashlib.sha256(
                str(card.get("content", "")).encode("utf-8")
            ).hexdigest()[:16],
        }
        for card in evidence_cards
    ]
    citation_indices = [
        c.get("source_index")
        for c in citations
        if isinstance(c, dict) and c.get("source_index") is not None
    ]
    canonical = json.dumps(
        {
            "query_sha256": query_sha256,
            "evidence": evidence_digests,
            "citation_indices": citation_indices,
            "model_used": model_used,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    receipt_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "receipt_sha256": receipt_sha256,
        "receipt_prefix": receipt_sha256[:16],
        "query_sha256_prefix": query_sha256[:16],
        "evidence_count": len(evidence_digests),
        "citation_indices": citation_indices,
        "model_used": model_used,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
