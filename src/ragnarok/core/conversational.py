"""Deterministic instant replies and empty-corpus system overviews for conversational UX."""

from __future__ import annotations

import re
from dataclasses import dataclass

_STRIP_TRAILING_PUNCT_RE = re.compile(r"[!?.,:;]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class InstantReply:
    """Predefined conversational or identity reply requiring no retrieval or LLM call."""

    intent: str
    reply: str


_INSTANT_REPLY_GROUPS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "greeting",
        (
            "hi",
            "hello",
            "hey",
            "howdy",
            "greetings",
            "good morning",
            "good afternoon",
            "good evening",
        ),
        (
            "Hello! I am RAGnarok. Upload documents in the Library or ask any technical "
            "question to get grounded, cited answers."
        ),
    ),
    (
        "farewell",
        ("bye", "goodbye", "see you", "see ya", "take care"),
        "Goodbye! Feel free to return anytime you have questions about your documents.",
    ),
    (
        "acknowledgment",
        ("thanks", "thank you", "thx", "ok", "okay"),
        "You're welcome! Let me know if you need anything else from your documents.",
    ),
    (
        "identity",
        (
            "who are you",
            "what are you",
            "introduce yourself",
            "what is your name",
        ),
        (
            "I am RAGnarok, a security-aware, document-grounded RAG assistant. I retrieve "
            "evidence from your indexed documents (DuckDB, Tantivy, and USearch INT8) and "
            "generate cited answers."
        ),
    ),
    (
        "capabilities",
        (
            "what can you do",
            "help",
            "how can you help",
            "how do i use this",
        ),
        (
            "You can upload documents (PDF, DOCX, Markdown, text, CSV, JSON, HTML, and code) "
            "in the Library tab, ask questions using Hybrid, Dense, or Lexical retrieval, and "
            "inspect grounded citations, SHA-256 receipts, and security telemetry in the Evidence "
            "and Metrics tabs."
        ),
    ),
    (
        "system_overview",
        (
            "what is ragnarok",
            "tell me about ragnarok",
            "how does ragnarok work",
        ),
        (
            "RAGnarok is a local-first, security-aware Retrieval-Augmented Generation (RAG) "
            "system combining DuckDB parent-child storage, Tantivy lexical search, USearch INT8 "
            "dense search, FlashRank ONNX reranking, and 4-Way Guardrails."
        ),
    ),
)

_INSTANT_REPLY_MAP: dict[str, InstantReply] = {
    phrase: InstantReply(intent=intent, reply=reply)
    for intent, phrases, reply in _INSTANT_REPLY_GROUPS
    for phrase in phrases
}

_RAES_OVERVIEW_PHRASES = frozenset(
    {
        "what is raes",
        "what is raes-opt",
        "tell me about raes",
        "explain raes",
    }
)

_RAES_OVERVIEW_TEXT = (
    "RAES (Risk-Aware Evidence Selection) — and its frozen production variant RAES-OPT — "
    "is RAGnarok's post-retrieval security and evidence-selection layer. It screens "
    "retrieved passages for indirect prompt injections, preserves conflicting evidence, "
    "and enforces cryptographic evidence integrity before answer generation.\n\n"
    "*(No matching documents were found in the Library, so this built-in system overview "
    "was shown. Upload your RAES documentation in the Library tab for cited answers.)*"
)


def _normalize_query(query: str) -> str:
    cleaned = _MULTI_SPACE_RE.sub(" ", (query or "").strip().lower())
    return _STRIP_TRAILING_PUNCT_RE.sub("", cleaned).strip()


def match_instant_reply(query: str) -> InstantReply | None:
    """Return a predefined instant reply only for exact normalized conversational/identity queries."""
    normalized = _normalize_query(query)
    if not normalized:
        return None
    return _INSTANT_REPLY_MAP.get(normalized)


def match_empty_corpus_overview(query: str) -> str | None:
    """Return a built-in RAES overview only when retrieval finds zero relevant chunks."""
    normalized = _normalize_query(query)
    if normalized in _RAES_OVERVIEW_PHRASES:
        return _RAES_OVERVIEW_TEXT
    return None
