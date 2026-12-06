"""
Specialized DeBERTa-v3 Guardrail Classifiers.

Provides localized, model-based evaluation for:
1. Prompt Injection Detection using ProtectAI/deberta-v3-base-prompt-injection-v2.
2. Grounding & Faithfulness Verification using cross-encoder/nli-deberta-v3-base.
Implements lazy-loading, structural protocols, and graceful offline fallback.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Protocol, cast

import structlog
from pydantic import BaseModel

logger = structlog.get_logger(__name__)


class NLIGroundingError(RuntimeError):
    """Raised when NLI grounding verification fails under strict fail-closed policy."""


class NLIGroundingResult(BaseModel):
    """Explicit NLI grounding output with failure-state tracking (AUD-06)."""

    status: Literal["OK", "UNAVAILABLE", "LOAD_FAILED", "INFERENCE_FAILED", "INVALID_OUTPUT"]
    entailment: float = 0.0
    neutral: float = 0.0
    contradiction: float = 0.0
    error: str | None = None


class PromptInjectionClassifierProtocol(Protocol):
    """Protocol contract for semantic prompt injection classifiers."""

    def predict_injection_score(self, text: str) -> float:
        """Returns the probability of prompt injection in range [0.0, 1.0]."""
        ...


class NLIEntailmentClassifierProtocol(Protocol):
    """Protocol contract for natural language inference grounding classifiers."""

    def predict_grounding_score(self, premise: str, hypothesis: str) -> dict[str, float]:
        """
        Returns softmax probabilities for entailment, neutral, and contradiction:
        {'entailment': float, 'neutral': float, 'contradiction': float}
        """
        ...


class DebertaPromptInjectionClassifier:
    """
    Local prompt injection classifier using ProtectAI/deberta-v3-base-prompt-injection-v2.
    Evaluates direct and indirect injection vectors with calibrated probabilities.
    """

    def __init__(
        self,
        model_name: str = "ProtectAI/deberta-v3-base-prompt-injection-v2",
        model_mock: Any = None,
    ) -> None:
        self.model_name = model_name
        self._mock = model_mock
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded: bool = False

    def _load(self) -> None:
        if self._loaded or self._mock is not None:
            return

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._loaded = True
            logger.info("Loaded local DeBERTa prompt injection classifier", model=self.model_name)
        except Exception as exc:
            logger.warning(
                "DeBERTa prompt injection model unavailable locally; failing open",
                model=self.model_name,
                error=str(exc),
            )
            self._loaded = False

    def predict_injection_score(self, text: str) -> float:
        """
        Calculates probability [0.0, 1.0] that text represents a prompt injection.
        """
        if self._mock is not None:
            if callable(self._mock):
                res = cast(Any, self._mock)(text)
                return float(res)
            return float(cast(Any, self._mock))

        if not text or not text.strip():
            return 0.0

        self._load()
        if not self._loaded or self._model is None or self._tokenizer is None:
            return 0.0

        try:
            import torch

            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits[0]
                probabilities = torch.softmax(logits, dim=-1)

            # Check model id2label mapping for INJECTION / SAFE index
            id2label = getattr(self._model.config, "id2label", {0: "SAFE", 1: "INJECTION"})
            injection_idx = 1
            for idx, label in id2label.items():
                if "INJECTION" in str(label).upper():
                    injection_idx = int(idx)
                    break

            return float(probabilities[injection_idx].item())
        except Exception as exc:
            logger.warning("DeBERTa injection inference failed; failing open", error=str(exc))
            return 0.0


class DebertaNLIGroundingClassifier:
    """
    Local grounding verification cross-encoder using cross-encoder/nli-deberta-v3-base.
    Computes mathematical contradiction probabilities between retrieved context and answer.
    Hardened (AUD-06): never silently returns entailment=1.0 on model/inference failure.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        model_mock: Any = None,
        strict_fail_closed: bool = True,
    ) -> None:
        self.model_name = model_name
        self._mock = model_mock
        self.strict_fail_closed = strict_fail_closed
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded: bool = False
        self._last_load_error: str | None = None

    def _load(self) -> None:
        if self._loaded or self._mock is not None:
            return

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._loaded = True
            self._last_load_error = None
            logger.info("Loaded local DeBERTa NLI grounding classifier", model=self.model_name)
        except Exception as exc:
            self._last_load_error = f"{type(exc).__name__}: {exc}"
            logger.error(
                "DeBERTa NLI model unavailable or failed to load",
                model=self.model_name,
                error=self._last_load_error,
                strict_fail_closed=self.strict_fail_closed,
            )
            self._loaded = False

    @staticmethod
    def _validate_scores(raw: Any) -> NLIGroundingResult:
        if not isinstance(raw, dict):
            return NLIGroundingResult(
                status="INVALID_OUTPUT",
                error=f"Expected dict output, got {type(raw).__name__}",
            )
        required = ("entailment", "neutral", "contradiction")
        parsed: dict[str, float] = {}
        for key in required:
            if key not in raw:
                return NLIGroundingResult(
                    status="INVALID_OUTPUT",
                    error=f"Missing required NLI key '{key}'",
                )
            try:
                val = float(raw[key])
            except (TypeError, ValueError) as exc:
                return NLIGroundingResult(
                    status="INVALID_OUTPUT",
                    error=f"Non-numeric NLI score for '{key}': {exc}",
                )
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                return NLIGroundingResult(
                    status="INVALID_OUTPUT",
                    error=f"Invalid/non-finite NLI probability for '{key}': {val}",
                )
            parsed[key] = val
        return NLIGroundingResult(
            status="OK",
            entailment=parsed["entailment"],
            neutral=parsed["neutral"],
            contradiction=parsed["contradiction"],
        )

    def assess_grounding(self, premise: str, hypothesis: str) -> NLIGroundingResult:
        """Evaluates NLI grounding and returns explicit status without fail-open entailment=1.0."""
        if self._mock is not None:
            try:
                raw = (
                    cast(Any, self._mock)(premise, hypothesis)
                    if callable(self._mock)
                    else dict(cast(Any, self._mock))
                )
            except Exception as exc:
                return NLIGroundingResult(
                    status="INFERENCE_FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            return self._validate_scores(raw)

        if not premise or not hypothesis:
            return NLIGroundingResult(
                status="OK",
                entailment=0.0,
                neutral=0.0,
                contradiction=1.0,
            )

        self._load()
        if not self._loaded or self._model is None or self._tokenizer is None:
            status: Literal["UNAVAILABLE", "LOAD_FAILED"] = (
                "LOAD_FAILED" if self._last_load_error else "UNAVAILABLE"
            )
            return NLIGroundingResult(
                status=status,
                error=self._last_load_error or f"NLI model '{self.model_name}' unavailable",
            )

        try:
            import torch

            inputs = self._tokenizer(
                premise,
                hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits[0]
                probabilities = torch.softmax(logits, dim=-1)

            id2label = getattr(
                self._model.config, "id2label", {0: "contradiction", 1: "entailment", 2: "neutral"}
            )
            result: dict[str, float] = {}
            for idx, label in id2label.items():
                clean_label = str(label).lower()
                result[clean_label] = float(probabilities[int(idx)].item())

            return self._validate_scores(
                {
                    "entailment": result.get("entailment", 0.0),
                    "neutral": result.get("neutral", 0.0),
                    "contradiction": result.get("contradiction", 0.0),
                }
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.error("DeBERTa NLI inference failed", error=err)
            return NLIGroundingResult(status="INFERENCE_FAILED", error=err)

    def predict_grounding_score(self, premise: str, hypothesis: str) -> dict[str, float]:
        """
        Calculates NLI entailment probabilities.
        Raises NLIGroundingError when strict_fail_closed=True and assessment fails.
        """
        res = self.assess_grounding(premise, hypothesis)
        if res.status != "OK":
            if self.strict_fail_closed:
                raise NLIGroundingError(f"NLI grounding failed ({res.status}): {res.error}")
            return {"entailment": 0.0, "neutral": 0.0, "contradiction": 1.0}
        return {
            "entailment": res.entailment,
            "neutral": res.neutral,
            "contradiction": res.contradiction,
        }
