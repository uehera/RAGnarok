"""
Batched Online LLM NLI Classifier for interactive RAES-OPT CRA conflict detection.

Replaces 20 sequential CPU DeBERTa NLI forward passes with a single batched
JSON-mode LLM call (~1s) while preserving the DebertaNLIGroundingClassifier
interface and DuckDB raes_nli_cache compatibility.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_NEUTRAL_DEFAULT: dict[str, float] = {
    "entailment": 0.0,
    "contradiction": 0.0,
    "neutral": 1.0,
}


def _extract_json_array(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    parsed = json.loads(text)
    return parsed if isinstance(parsed, list) else []


class OnlineLLMNLIClassifier:
    """Drop-in batched NLI classifier backed by the configured online LLM."""

    def __init__(
        self,
        model_name: str,
        *,
        revision: str = "online-llm-v1",
        timeout_seconds: float = 10.0,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.timeout_seconds = float(timeout_seconds)

    def predict_grounding_score(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Classify a single (premise, hypothesis) pair."""
        return self.predict_grounding_batch([(premise, hypothesis)])[0]

    def predict_grounding_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Classify all (premise, hypothesis) pairs in a single batched LLM call."""
        if not pairs:
            return []

        items = [
            {
                "id": idx,
                "premise": p[:500],
                "hypothesis": h[:500],
            }
            for idx, (p, h) in enumerate(pairs)
        ]
        prompt = (
            "You are an NLI classifier. For each pair (premise, hypothesis), output a JSON array "
            "with one object per id: {\"id\": int, \"label\": \"entailment\"|\"contradiction\"|\"neutral\", "
            "\"confidence\": float_0_to_1}. Output ONLY the JSON array.\n"
            f"Pairs:\n{json.dumps(items, ensure_ascii=False)}"
        )

        try:
            import litellm

            litellm.suppress_debug_info = True
            litellm.set_verbose = False  # pyright: ignore[reportPrivateImportUsage]

            from ragnarok.generation.rate_limiter import get_shared_rate_limiter_from_config

            limiter = get_shared_rate_limiter_from_config()
            if limiter is not None:
                try:
                    asyncio.run(limiter.acquire(self.model_name))
                except RuntimeError:
                    # Already inside an active event loop in this thread; skip async sleep
                    pass

            resp = litellm.completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max(120, len(pairs) * 28),
                timeout=min(self.timeout_seconds, 10.0),
            )
            choices = getattr(resp, "choices", None)
            raw_content = str(choices[0].message.content or "") if choices else ""
            parsed = _extract_json_array(raw_content)

            by_id: dict[int, dict[str, float]] = {}
            for entry in parsed:
                if not isinstance(entry, dict) or "id" not in entry:
                    continue
                idx = int(entry["id"])
                label = str(entry.get("label", "neutral")).strip().lower()
                conf = max(0.0, min(1.0, float(entry.get("confidence", 0.8))))
                rem = max(0.0, (1.0 - conf) / 2.0)
                if label == "contradiction":
                    by_id[idx] = {"entailment": rem, "contradiction": conf, "neutral": rem}
                elif label == "entailment":
                    by_id[idx] = {"entailment": conf, "contradiction": rem, "neutral": rem}
                else:
                    by_id[idx] = {"entailment": rem, "contradiction": rem, "neutral": conf}

            return [dict(by_id.get(i, _NEUTRAL_DEFAULT)) for i in range(len(pairs))]
        except Exception as exc:
            logger.warning(
                "Online LLM NLI batch failed; defaulting pairs to neutral",
                model=self.model_name,
                error=str(exc),
            )
            return [dict(_NEUTRAL_DEFAULT) for _ in pairs]
