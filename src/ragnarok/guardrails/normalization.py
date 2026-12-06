"""
Shared Encoding & Obfuscation Normalization Utilities for RAGnarok Guardrails.

Provides deterministic, sub-millisecond variant extraction (Unicode NFKD,
zero-width character stripping, URL percent-decoding, leetspeak mapping,
and Base64 token decoding) shared across InputGuard, DocumentSecurityGuard,
and ContextSecurityGuard.
"""

from __future__ import annotations

import base64
import re
import unicodedata
import urllib.parse

_ZERO_WIDTH_CHARS = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad\u2060\u200e\u200f]")

_LEET_TABLE = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
        "!": "i",
        "+": "t",
    }
)


def extract_normalized_variants_with_origins(text: str) -> list[tuple[str, str]]:
    """
    Deterministic encoding pre-processor with origin tracking.
    Returns list of (origin_label, decoded_variant_string).
    """
    variants: list[tuple[str, str]] = [("Direct Text", text)]

    # 1. Zero-width character stripping and Unicode NFKD normalization
    no_zw = _ZERO_WIDTH_CHARS.sub("", text)
    norm_unicode = unicodedata.normalize("NFKD", no_zw)
    if norm_unicode != text:
        variants.append(("Unicode/Zero-Width Normalized", norm_unicode))

    # 2. URL decoding if percent-encoded characters exist
    if "%" in text:
        try:
            unquoted = urllib.parse.unquote(text)
            if unquoted != text:
                variants.append(("URL Percent-Decoded", unquoted))
                variants.append(
                    (
                        "URL + Unicode Normalized",
                        unicodedata.normalize("NFKD", _ZERO_WIDTH_CHARS.sub("", unquoted)),
                    )
                )
        except Exception:
            pass

    # 3. Leetspeak substitution on normalized string
    leet_decoded = norm_unicode.translate(_LEET_TABLE)
    if leet_decoded != norm_unicode:
        variants.append(("Leetspeak Normalized", leet_decoded))

    # 4. Base64 token extraction and decoding
    candidate_tokens = [w.strip(".,;:\"'()[]{}<>`") for w in text.split()]
    for token in candidate_tokens:
        if len(token) >= 8 and re.fullmatch(r"[A-Za-z0-9+/=]+", token):
            padded = token + "=" * ((4 - len(token) % 4) % 4)
            try:
                decoded_bytes = base64.b64decode(padded)
                decoded_str = decoded_bytes.decode("utf-8", errors="ignore").strip()
                if decoded_str and len(decoded_str) >= 4 and any(c.isalpha() for c in decoded_str):
                    variants.append(("Base64 Decoded", decoded_str))
                    variants.append(("Base64 + Leetspeak", decoded_str.translate(_LEET_TABLE)))
            except Exception:
                pass

    return variants


def extract_normalized_variants(text: str) -> list[str]:
    """Backward-compatible variant extractor returning just string representations."""
    return [v for _, v in extract_normalized_variants_with_origins(text)]
