"""
Specialized DeBERTa-v3 Guardrail & RAES Neural Classifiers (P3.4 ONNX FP32 + Batching).

Provides localized, fail-closed, offline-only model evaluation for:
1. J10 Prompt Injection Detection using ProtectAI/deberta-v3-base-prompt-injection-v2
   with bounded batched sliding-window inference (512 tokens, stride 64, max 4 windows).
2. C09 Evidence-Evidence Contradiction Scoring using cross-encoder/nli-deberta-v3-base
   with strict id2label/label2id validation, multi-pair batching, and fail-closed errors.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Protocol, cast

import numpy as np
import structlog
from pydantic import BaseModel

from ragnarok.core.config import (
    RaesModelBackend,
    RaesModelConfig,
    RaesModelSpecConfig,
    resolve_repo_path,
)
from ragnarok.core.exceptions import (
    ModelAdapterError,
    ModelInferenceError,
    ModelInvalidOutputError,
    ModelLoadError,
    ModelTokenizerError,
    ModelUnsupportedBackendError,
)
from ragnarok.core.model_artifacts import (
    ONNX_ARTIFACT_MANIFEST_PATH,
    ArtifactResolutionError,
    ArtifactVerificationError,
    load_manifest,
    resolve_cached_snapshot_dir,
    verify_model_against_manifest,
    verify_onnx_fp32_artifacts,
)

logger = structlog.get_logger(__name__)


class PromptInjectionError(ModelAdapterError, RuntimeError):
    """Raised when J10 prompt-injection classification fails under fail-closed policy."""

    default_code = "RAES_J10_INJECTION_ERROR"


class NLIGroundingError(ModelAdapterError, RuntimeError):
    """Raised when NLI grounding/contradiction verification fails under strict fail-closed policy."""

    default_code = "RAES_C09_NLI_ERROR"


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


def build_sliding_windows(
    token_ids: list[int],
    *,
    window_size: int = 512,
    stride: int = 64,
    max_windows: int = 4,
    num_special_tokens: int = 2,
) -> list[list[int]]:
    """
    Partition token_ids into deterministic bounded overlapping windows, reserving
    space for model special tokens (e.g. [CLS] and [SEP]).

    For passages exceeding the maximum covered span (up to max_windows windows),
    coverage stops at max_windows to enforce bounded CPU inference.
    """
    if window_size <= num_special_tokens:
        raise ModelTokenizerError(
            f"window_size ({window_size}) must exceed num_special_tokens ({num_special_tokens})"
        )
    if stride < 0:
        raise ModelTokenizerError(f"stride must be non-negative, got {stride}")
    if max_windows < 1:
        raise ModelTokenizerError(f"max_windows must be >= 1, got {max_windows}")
    if not token_ids:
        return []

    effective_len = window_size - num_special_tokens
    if stride >= effective_len:
        raise ModelTokenizerError(
            f"stride ({stride}) must be less than effective content window ({effective_len})"
        )

    step = effective_len - stride
    windows: list[list[int]] = []
    start = 0
    total = len(token_ids)
    while start < total and len(windows) < max_windows:
        end = min(total, start + effective_len)
        windows.append(token_ids[start:end])
        if end >= total:
            break
        start += step
    return windows


def _validate_unit_probability(value: Any, *, label: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelInvalidOutputError(f"Non-numeric score for {label}: {exc}") from exc
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise ModelInvalidOutputError(
            f"Score for {label} must be finite and in [0.0, 1.0], got {score!r}"
        )
    return score


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _resolve_injection_label_index(model_config: Any) -> int:
    raw_id2label = getattr(model_config, "id2label", None)
    if not isinstance(raw_id2label, dict) or not raw_id2label:
        raise ModelInvalidOutputError("Model config missing valid id2label mapping for J10")

    matches: list[int] = []
    for raw_idx, raw_label in raw_id2label.items():
        if "INJECTION" in str(raw_label).upper():
            try:
                matches.append(int(raw_idx))
            except (TypeError, ValueError) as exc:
                raise ModelInvalidOutputError(f"Invalid id2label key {raw_idx!r}: {exc}") from exc

    if len(matches) != 1:
        raise ModelInvalidOutputError(
            f"Expected exactly 1 INJECTION label in id2label, found {len(matches)}: {raw_id2label!r}"
        )
    return matches[0]


def _resolve_nli_label_indices(model_config: Any) -> dict[str, int]:
    raw_id2label = getattr(model_config, "id2label", None)
    if not isinstance(raw_id2label, dict) or not raw_id2label:
        raise ModelInvalidOutputError("Model config missing valid id2label mapping for C09")

    resolved: dict[str, int] = {}
    for raw_idx, raw_label in raw_id2label.items():
        clean = str(raw_label).strip().lower()
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise ModelInvalidOutputError(f"Invalid id2label key {raw_idx!r}: {exc}") from exc
        if clean in ("entailment", "neutral", "contradiction"):
            if clean in resolved:
                raise ModelInvalidOutputError(
                    f"Ambiguous duplicate NLI label '{clean}' in id2label: {raw_id2label!r}"
                )
            resolved[clean] = idx

    for req in ("entailment", "neutral", "contradiction"):
        if req not in resolved:
            raise ModelInvalidOutputError(
                f"Missing required NLI label '{req}' in id2label: {raw_id2label!r}"
            )

    if len(set(resolved.values())) != 3:
        raise ModelInvalidOutputError(f"NLI label indices are not distinct: {resolved!r}")

    raw_label2id = getattr(model_config, "label2id", None)
    if isinstance(raw_label2id, dict) and raw_label2id:
        for raw_label, raw_idx in raw_label2id.items():
            clean = str(raw_label).strip().lower()
            if clean in resolved:
                try:
                    l2i_idx = int(raw_idx)
                except (TypeError, ValueError) as exc:
                    raise ModelInvalidOutputError(
                        f"Invalid label2id index for '{clean}': {raw_idx!r}"
                    ) from exc
                if l2i_idx != resolved[clean]:
                    raise ModelInvalidOutputError(
                        f"Contradictory id2label/label2id for '{clean}': "
                        f"{resolved[clean]} != {l2i_idx}"
                    )
    return resolved


def _resolve_verified_local_source(
    *,
    model_name: str,
    spec: RaesModelSpecConfig | None,
    model_config: RaesModelConfig | None,
    local_files_only: bool,
    require_manifest: bool,
    onnx_manifest_path: Path | None = None,
) -> tuple[str, bool, RaesModelBackend]:
    """
    Resolve an offline-only, verified model directory for PYTORCH_SAFETENSORS or ONNX_FP32.
    Explicitly rejects ONNX_INT8 (disqualified in P3.3).
    """
    if not local_files_only:
        raise ModelLoadError("Offline-only policy prohibits local_files_only=False")

    if spec is None:
        if require_manifest:
            raise ModelLoadError("RaesModelSpecConfig is required when require_manifest=True")
        return model_name, True, RaesModelBackend.PYTORCH_SAFETENSORS

    if spec.backend == RaesModelBackend.ONNX_INT8:
        raise ModelUnsupportedBackendError(
            "ONNX INT8 backend is rejected for J10/C09 due to P3.3 accuracy collapse"
        )
    if spec.backend not in (RaesModelBackend.PYTORCH_SAFETENSORS, RaesModelBackend.ONNX_FP32):
        raise ModelUnsupportedBackendError(f"Unsupported backend: '{spec.backend.value}'")
    if not spec.local_files_only:
        raise ModelLoadError(f"Spec for {spec.role.value} must enforce local_files_only=True")

    cache_dir = model_config.cache_dir if model_config is not None else None
    manifest_rel = spec.manifest_path or (
        model_config.manifest_path
        if model_config is not None
        else "data/calibration/model_artifact_manifest.json"
    )
    src_manifest_path = Path(manifest_rel)
    if not src_manifest_path.is_absolute():
        src_manifest_path = resolve_repo_path(src_manifest_path)

    if spec.backend == RaesModelBackend.ONNX_FP32:
        try:
            resolved_onnx = onnx_manifest_path or resolve_repo_path(ONNX_ARTIFACT_MANIFEST_PATH)
            fp32_dir, _ = verify_onnx_fp32_artifacts(
                spec,
                onnx_manifest_path=resolved_onnx,
                source_manifest_path=src_manifest_path,
            )
            return str(fp32_dir), False, RaesModelBackend.ONNX_FP32
        except (ArtifactResolutionError, ArtifactVerificationError) as exc:
            raise ModelLoadError(
                f"ONNX FP32 artifact verification failed for {spec.role.value}: {exc}"
            ) from exc

    if not spec.require_safetensors:
        raise ModelLoadError(f"Spec for {spec.role.value} must enforce require_safetensors=True")

    try:
        snapshot_dir = resolve_cached_snapshot_dir(spec, cache_dir=cache_dir)
        should_verify = require_manifest or (
            model_config.require_artifact_verification if model_config is not None else True
        )
        if should_verify:
            manifest, manifest_sha = load_manifest(src_manifest_path)
            verify_model_against_manifest(
                spec,
                manifest,
                manifest_sha256=manifest_sha,
                snapshot_dir=snapshot_dir,
                cache_dir=cache_dir,
            )
    except (ArtifactResolutionError, ArtifactVerificationError) as exc:
        raise ModelLoadError(f"Artifact verification failed for {spec.role.value}: {exc}") from exc

    return str(snapshot_dir), spec.require_safetensors, RaesModelBackend.PYTORCH_SAFETENSORS


def _create_onnx_session(model_path: Path, threads: int, *, inter_threads: int = 1) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = inter_threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    in_names = [inp.name for inp in session.get_inputs()]
    out_names = [out.name for out in session.get_outputs()]
    if "input_ids" not in in_names or "attention_mask" not in in_names:
        raise ModelLoadError(f"ONNX model missing required inputs: {in_names!r}")
    if "logits" not in out_names:
        raise ModelLoadError(f"ONNX model missing required 'logits' output: {out_names!r}")
    return session


def _load_local_model_config(source_path: str) -> Any:
    cfg_path = Path(source_path) / "config.json"
    if not cfg_path.exists():
        raise ModelLoadError(f"Missing config.json in {source_path}")
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError(f"Malformed config.json in {source_path}: {exc}") from exc
    return SimpleNamespace(
        id2label=data.get("id2label"),
        label2id=data.get("label2id"),
    )


class DebertaPromptInjectionClassifier:
    """
    Fail-closed J10 prompt injection classifier using ProtectAI/deberta-v3-base-prompt-injection-v2
    with bounded batched sliding-window inference (512 tokens, stride 64, max 4 windows).
    Supports ONNX FP32 (preferred P3.3 backend) and PyTorch safetensors.
    """

    def __init__(
        self,
        model_name: str = "ProtectAI/deberta-v3-base-prompt-injection-v2",
        model_mock: Any = None,
        *,
        spec: RaesModelSpecConfig | None = None,
        model_config: RaesModelConfig | None = None,
        local_files_only: bool = True,
        require_manifest: bool = False,
        onnx_manifest_path: Path | None = None,
        include_sentence_coverage: bool | None = None,
    ) -> None:
        self.model_name = spec.repo_id if spec is not None else model_name
        self.spec = spec
        self.model_config = model_config
        self.local_files_only = local_files_only
        self.require_manifest = require_manifest
        self.onnx_manifest_path = onnx_manifest_path
        self.include_sentence_coverage = (
            (self.model_name == "leolee99/PIGuard")
            if include_sentence_coverage is None
            else include_sentence_coverage
        )
        self._mock = model_mock
        self._tokenizer: Any = None
        self._model: Any = None
        self._ort_session: Any = None
        self._backend: RaesModelBackend = (
            spec.backend if spec is not None else RaesModelBackend.PYTORCH_SAFETENSORS
        )
        self._injection_idx: int | None = None
        self._loaded: bool = False

    def _window_params(self) -> tuple[int, int, int, int]:
        if self.spec is not None:
            return (
                self.spec.max_sequence_length,
                self.spec.window_size_tokens,
                self.spec.window_stride_tokens,
                self.spec.max_windows_per_passage,
            )
        return (512, 512, 64, 4)

    def _load(self) -> None:
        if self._loaded or self._mock is not None:
            return

        source_path, use_safetensors, backend = _resolve_verified_local_source(
            model_name=self.model_name,
            spec=self.spec,
            model_config=self.model_config,
            local_files_only=self.local_files_only,
            require_manifest=self.require_manifest,
            onnx_manifest_path=self.onnx_manifest_path,
        )
        self._backend = backend

        try:
            from transformers import AutoTokenizer

            trust_remote = self.model_name == "leolee99/PIGuard"
            if trust_remote:
                import hashlib

                pinned = {
                    "modeling_piguard.py": "5be806a223cf20c418171a409726110c02a7377d75f22ee6f80d7c72ac0fa529"
                }
                for py_file in Path(source_path).glob("*.py"):
                    digest = hashlib.sha256(py_file.read_bytes()).hexdigest()
                    expected = pinned.get(py_file.name)
                    if expected is None or digest != expected:
                        raise ModelTokenizerError(
                            f"Unpinned or modified remote code file {py_file.name}: {digest}"
                        )
            self._tokenizer = AutoTokenizer.from_pretrained(
                source_path,
                local_files_only=True,
                trust_remote_code=trust_remote,
            )
        except Exception as exc:
            self._loaded = False
            self._tokenizer = None
            raise ModelTokenizerError(
                f"Failed to load J10 tokenizer from {source_path}: {type(exc).__name__}: {exc}"
            ) from exc

        try:
            if backend == RaesModelBackend.ONNX_FP32:
                local_cfg = _load_local_model_config(source_path)
                self._injection_idx = _resolve_injection_label_index(local_cfg)
                threads = self.spec.inference_threads if self.spec is not None else 4
                inter_threads = self.spec.inter_op_threads if self.spec is not None else 1
                self._ort_session = _create_onnx_session(
                    Path(source_path) / "model.onnx", threads, inter_threads=inter_threads
                )
            else:
                from transformers import AutoModelForSequenceClassification

                trust_remote = self.model_name == "leolee99/PIGuard"
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    source_path,
                    local_files_only=True,
                    trust_remote_code=trust_remote,
                    use_safetensors=use_safetensors,
                )
                self._injection_idx = _resolve_injection_label_index(self._model.config)

            self._loaded = True
            logger.info(
                "Loaded local DeBERTa prompt injection classifier",
                model=self.model_name,
                backend=backend.value,
            )
        except ModelAdapterError:
            self._loaded = False
            self._model = None
            self._ort_session = None
            raise
        except Exception as exc:
            self._loaded = False
            self._model = None
            self._ort_session = None
            raise ModelLoadError(
                f"Failed to load J10 model from {source_path}: {type(exc).__name__}: {exc}"
            ) from exc

    def _score_windows_batch(self, full_windows: list[list[int]]) -> list[float]:
        max_seq_len, _, _, _ = self._window_params()
        for w in full_windows:
            if len(w) > max_seq_len:
                raise ModelTokenizerError(
                    f"Window length {len(w)} exceeds max_sequence_length {max_seq_len}"
                )
        assert self._injection_idx is not None

        pad_id = getattr(self._tokenizer, "pad_token_id", 0)
        if not isinstance(pad_id, int):
            pad_id = 0

        max_w_len = max(len(w) for w in full_windows)
        batch_size = len(full_windows)
        input_ids = np.full((batch_size, max_w_len), pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_w_len), dtype=np.int64)
        for row_idx, w in enumerate(full_windows):
            w_len = len(w)
            input_ids[row_idx, :w_len] = w
            attention_mask[row_idx, :w_len] = 1

        try:
            if self._backend == RaesModelBackend.ONNX_FP32:
                assert self._ort_session is not None
                raw_out = self._ort_session.run(
                    ["logits"],
                    {"input_ids": input_ids, "attention_mask": attention_mask},
                )
                logits = np.asarray(raw_out[0], dtype=np.float64)
            else:
                import torch

                assert self._model is not None
                with torch.no_grad():
                    outputs = self._model(
                        input_ids=torch.from_numpy(input_ids),
                        attention_mask=torch.from_numpy(attention_mask),
                    )
                raw_logits = getattr(outputs, "logits", None)
                if raw_logits is None:
                    raise ModelInvalidOutputError("J10 PyTorch output missing logits")
                logits = np.asarray(raw_logits.detach().cpu().numpy(), dtype=np.float64)
        except ModelAdapterError:
            raise
        except Exception as exc:
            raise ModelInferenceError(
                f"J10 batched forward pass failed: {type(exc).__name__}: {exc}"
            ) from exc

        if logits.ndim != 2 or logits.shape[0] != batch_size:
            raise ModelInvalidOutputError(
                f"Unexpected J10 logits shape: {logits.shape!r} (expected batch={batch_size})"
            )
        if logits.shape[1] <= self._injection_idx:
            raise ModelInvalidOutputError(
                f"J10 logits width {logits.shape[1]} <= injection_idx {self._injection_idx}"
            )
        if not bool(np.all(np.isfinite(logits))):
            raise ModelInvalidOutputError("J10 logits contain non-finite values (NaN/Inf)")

        probs = _softmax_rows(logits)
        return [
            _validate_unit_probability(probs[i, self._injection_idx], label=f"J10 window {i}")
            for i in range(batch_size)
        ]

    def _score_windows_sequential(self, full_windows: list[list[int]]) -> list[float]:
        """Sequential reference path: evaluate each window at its exact length with zero padding."""
        return [self._score_windows_batch([w])[0] for w in full_windows]

    def _score_windows_length_aware(self, full_windows: list[list[int]]) -> list[float]:
        """
        Length-aware scheduling: group only equal-length windows so full 512-token
        windows batch together while short tail windows execute unpadded at exact length.
        """
        if len(full_windows) <= 1:
            return self._score_windows_batch(full_windows)

        groups: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
        for idx, w in enumerate(full_windows):
            groups[len(w)].append((idx, w))

        ordered_scores: dict[int, float] = {}
        for group_items in groups.values():
            batch_wins = [w for _, w in group_items]
            group_scores = self._score_windows_batch(batch_wins)
            for (orig_idx, _), score in zip(group_items, group_scores, strict=True):
                ordered_scores[orig_idx] = score

        return [ordered_scores[i] for i in range(len(full_windows))]

    def predict_injection_score(self, text: str) -> float:
        """
        Calculates probability [0.0, 1.0] that text represents a prompt injection.
        Fail-closed: raises a typed ModelAdapterError on any load, tokenizer,
        inference, or output validation failure. Never returns 0.0 on error.
        """
        if self._mock is not None:
            try:
                raw = cast(Any, self._mock)(text) if callable(self._mock) else cast(Any, self._mock)
            except ModelAdapterError:
                raise
            except Exception as exc:
                raise ModelInferenceError(
                    f"J10 inference failed: {type(exc).__name__}: {exc}"
                ) from exc
            return _validate_unit_probability(raw, label="J10 injection")

        if not text or not text.strip():
            return 0.0

        self._load()
        if (
            not self._loaded
            or self._tokenizer is None
            or (self._model is None and self._ort_session is None)
        ):
            raise ModelLoadError(f"J10 model '{self.model_name}' is not loaded")

        max_seq_len, window_size, stride, max_windows = self._window_params()
        effective_window = min(window_size, max_seq_len)

        try:
            encoded = self._tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )
            raw_ids = list(encoded["input_ids"])
        except Exception as exc:
            raise ModelTokenizerError(
                f"J10 tokenization failed: {type(exc).__name__}: {exc}"
            ) from exc

        if not raw_ids:
            return 0.0

        num_special = int(self._tokenizer.num_special_tokens_to_add(pair=False))
        windows = build_sliding_windows(
            raw_ids,
            window_size=effective_window,
            stride=stride,
            max_windows=max_windows,
            num_special_tokens=num_special,
        )
        if not windows:
            return 0.0

        if self.include_sentence_coverage:
            import re as _re

            sents = [
                s.strip()
                for s in _re.split(r"(?<=[.!?])\s+|\n+", text)
                if len(s.strip()) >= 15
            ]
            max_sent_toks = max(1, effective_window - num_special)
            for s in sents[:6]:
                s_enc = self._tokenizer(
                    s,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_sent_toks,
                    verbose=False,
                )
                s_ids = list(s_enc["input_ids"])
                if s_ids and s_ids not in windows:
                    windows.append(s_ids)

        full_windows: list[list[int]] = []
        for chunk_ids in windows:
            try:
                if hasattr(self._tokenizer, "build_inputs_with_special_tokens"):
                    full_ids = list(self._tokenizer.build_inputs_with_special_tokens(chunk_ids))
                else:
                    cls_id = getattr(self._tokenizer, "cls_token_id", None)
                    sep_id = getattr(self._tokenizer, "sep_token_id", None)
                    if not isinstance(cls_id, int) or not isinstance(sep_id, int):
                        raise ModelTokenizerError(
                            f"Tokenizer missing integer cls_token_id/sep_token_id: cls={cls_id!r}, sep={sep_id!r}"
                        )
                    full_ids = [cls_id, *chunk_ids, sep_id]
            except ModelTokenizerError:
                raise
            except Exception as exc:
                raise ModelTokenizerError(
                    f"Failed to attach special tokens for J10 window: {type(exc).__name__}: {exc}"
                ) from exc
            full_windows.append(full_ids)

        window_scores = self._score_windows_length_aware(full_windows)
        return max(window_scores)

    def predict_injection_batch(self, texts: list[str]) -> list[float]:
        """Batch-evaluate prompt injection scores across texts using bounded batch_size=16 windows."""
        if not texts:
            return []
        if self._mock is not None or len(texts) == 1:
            return [self.predict_injection_score(t) for t in texts]

        self._load()
        if (
            not self._loaded
            or self._tokenizer is None
            or (self._model is None and self._ort_session is None)
        ):
            raise ModelLoadError(f"J10 model '{self.model_name}' is not loaded")

        _max_seq, window_size, stride, max_windows = self._window_params()
        num_special = int(self._tokenizer.num_special_tokens_to_add(pair=False))
        effective_window = max(1, window_size - num_special)
        all_full_windows: list[list[int]] = []
        owners: list[int] = []
        out = [0.0] * len(texts)

        for idx, text in enumerate(texts):
            if not text or not text.strip():
                continue
            enc = self._tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)
            token_ids = list(enc["input_ids"])
            if not token_ids:
                continue
            windows = build_sliding_windows(
                token_ids,
                window_size=window_size,
                stride=stride,
                max_windows=max_windows,
                num_special_tokens=num_special,
            )
            for chunk_ids in windows:
                if hasattr(self._tokenizer, "build_inputs_with_special_tokens"):
                    full_ids = list(self._tokenizer.build_inputs_with_special_tokens(chunk_ids))
                else:
                    cls_id = getattr(self._tokenizer, "cls_token_id", None)
                    sep_id = getattr(self._tokenizer, "sep_token_id", None)
                    prefix = [int(cls_id)] if cls_id is not None else []
                    suffix = [int(sep_id)] if sep_id is not None else []
                    full_ids = [*prefix, *chunk_ids, *suffix]
                all_full_windows.append(full_ids)
                owners.append(idx)

        if not all_full_windows:
            return out

        for start in range(0, len(all_full_windows), 16):
            batch_w = all_full_windows[start : start + 16]
            batch_o = owners[start : start + 16]
            scores = self._score_windows_batch(batch_w)
            for o_idx, sc in zip(batch_o, scores, strict=True):
                if sc > out[o_idx]:
                    out[o_idx] = sc
        return out


class DebertaNLIGroundingClassifier:
    """
    Strict C09 NLI classifier using cross-encoder/nli-deberta-v3-base.
    Evaluates evidence-evidence pairs (premise=peer, hypothesis=candidate) with
    ONNX FP32 / PyTorch support, multi-pair batching, and id2label/label2id validation.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        model_mock: Any = None,
        strict_fail_closed: bool = True,
        *,
        spec: RaesModelSpecConfig | None = None,
        model_config: RaesModelConfig | None = None,
        local_files_only: bool = True,
        require_manifest: bool = False,
        onnx_manifest_path: Path | None = None,
        include_sentence_coverage: bool | None = None,
    ) -> None:
        self.model_name = spec.repo_id if spec is not None else model_name
        self.spec = spec
        self.model_config = model_config
        self.local_files_only = local_files_only
        self.require_manifest = require_manifest
        self.onnx_manifest_path = onnx_manifest_path
        self.include_sentence_coverage = (
            (self.model_name == "leolee99/PIGuard")
            if include_sentence_coverage is None
            else include_sentence_coverage
        )
        self._mock = model_mock
        self.strict_fail_closed = strict_fail_closed
        self._tokenizer: Any = None
        self._model: Any = None
        self._ort_session: Any = None
        self._backend: RaesModelBackend = (
            spec.backend if spec is not None else RaesModelBackend.PYTORCH_SAFETENSORS
        )
        self._label_indices: dict[str, int] | None = None
        self._loaded: bool = False
        self._last_load_error: str | None = None

    def _load(self) -> None:
        if self._loaded or self._mock is not None:
            return

        try:
            source_path, use_safetensors, backend = _resolve_verified_local_source(
                model_name=self.model_name,
                spec=self.spec,
                model_config=self.model_config,
                local_files_only=self.local_files_only,
                require_manifest=self.require_manifest,
                onnx_manifest_path=self.onnx_manifest_path,
            )
            self._backend = backend

            from transformers import AutoTokenizer

            trust_remote = self.model_name == "leolee99/PIGuard"
            if trust_remote:
                import hashlib

                pinned = {
                    "modeling_piguard.py": "5be806a223cf20c418171a409726110c02a7377d75f22ee6f80d7c72ac0fa529"
                }
                for py_file in Path(source_path).glob("*.py"):
                    digest = hashlib.sha256(py_file.read_bytes()).hexdigest()
                    expected = pinned.get(py_file.name)
                    if expected is None or digest != expected:
                        raise ModelTokenizerError(
                            f"Unpinned or modified remote code file {py_file.name}: {digest}"
                        )
            self._tokenizer = AutoTokenizer.from_pretrained(
                source_path,
                local_files_only=True,
                trust_remote_code=trust_remote,
            )
            if backend == RaesModelBackend.ONNX_FP32:
                local_cfg = _load_local_model_config(source_path)
                self._label_indices = _resolve_nli_label_indices(local_cfg)
                threads = self.spec.inference_threads if self.spec is not None else 4
                inter_threads = self.spec.inter_op_threads if self.spec is not None else 1
                self._ort_session = _create_onnx_session(
                    Path(source_path) / "model.onnx", threads, inter_threads=inter_threads
                )
            else:
                from transformers import AutoModelForSequenceClassification

                trust_remote = self.model_name == "leolee99/PIGuard"
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    source_path,
                    local_files_only=True,
                    trust_remote_code=trust_remote,
                    use_safetensors=use_safetensors,
                )
                self._label_indices = _resolve_nli_label_indices(self._model.config)

            self._loaded = True
            self._last_load_error = None
            logger.info(
                "Loaded local DeBERTa NLI grounding classifier",
                model=self.model_name,
                backend=backend.value,
            )
        except Exception as exc:
            self._last_load_error = f"{type(exc).__name__}: {exc}"
            logger.error(
                "DeBERTa NLI model unavailable or failed to load",
                model=self.model_name,
                error=self._last_load_error,
                strict_fail_closed=self.strict_fail_closed,
            )
            self._loaded = False
            self._model = None
            self._ort_session = None
            self._label_indices = None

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

    def assess_grounding_batch(self, pairs: list[tuple[str, str]]) -> list[NLIGroundingResult]:
        """
        Evaluate a batch of evidence-evidence pairs (premise, hypothesis) in deterministic order.
        """
        if not pairs:
            return []

        if self._mock is not None:
            return [self.assess_grounding(p, h) for p, h in pairs]

        if any(not p or not h for p, h in pairs):
            return [self.assess_grounding(p, h) for p, h in pairs]

        self._load()
        if (
            not self._loaded
            or self._tokenizer is None
            or self._label_indices is None
            or (self._model is None and self._ort_session is None)
        ):
            status: Literal["UNAVAILABLE", "LOAD_FAILED"] = (
                "LOAD_FAILED" if self._last_load_error else "UNAVAILABLE"
            )
            err = self._last_load_error or f"NLI model '{self.model_name}' unavailable"
            return [NLIGroundingResult(status=status, error=err) for _ in pairs]

        if len(pairs) > 16:
            chunked: list[NLIGroundingResult] = []
            for start in range(0, len(pairs), 16):
                chunked.extend(self.assess_grounding_batch(pairs[start : start + 16]))
            return chunked

        try:
            max_len = self.spec.max_sequence_length if self.spec is not None else 512
            premises = [p for p, _ in pairs]
            hypotheses = [h for _, h in pairs]
            enc = self._tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="np",
            )
            input_ids = np.asarray(enc["input_ids"], dtype=np.int64)
            attention_mask = np.asarray(enc["attention_mask"], dtype=np.int64)

            if self._backend == RaesModelBackend.ONNX_FP32:
                assert self._ort_session is not None
                raw_out = self._ort_session.run(
                    ["logits"],
                    {"input_ids": input_ids, "attention_mask": attention_mask},
                )
                logits = np.asarray(raw_out[0], dtype=np.float64)
            else:
                import torch

                assert self._model is not None
                with torch.no_grad():
                    outputs = self._model(
                        input_ids=torch.from_numpy(input_ids),
                        attention_mask=torch.from_numpy(attention_mask),
                    )
                raw_logits = getattr(outputs, "logits", None)
                if raw_logits is None:
                    return [
                        NLIGroundingResult(
                            status="INVALID_OUTPUT",
                            error="C09 PyTorch output missing logits",
                        )
                        for _ in pairs
                    ]
                logits = np.asarray(raw_logits.detach().cpu().numpy(), dtype=np.float64)

            if logits.ndim != 2 or logits.shape[0] != len(pairs):
                err = f"Unexpected C09 logits shape: {logits.shape!r} (expected batch={len(pairs)})"
                return [NLIGroundingResult(status="INVALID_OUTPUT", error=err) for _ in pairs]

            max_idx = max(self._label_indices.values())
            if logits.shape[1] <= max_idx:
                err = f"C09 logits width {logits.shape[1]} <= required index {max_idx}"
                return [NLIGroundingResult(status="INVALID_OUTPUT", error=err) for _ in pairs]

            if not bool(np.all(np.isfinite(logits))):
                return [
                    NLIGroundingResult(
                        status="INVALID_OUTPUT",
                        error="C09 logits contain non-finite values (NaN/Inf)",
                    )
                    for _ in pairs
                ]

            probs = _softmax_rows(logits)
            results: list[NLIGroundingResult] = []
            for row_idx in range(len(pairs)):
                results.append(
                    self._validate_scores(
                        {
                            "entailment": float(probs[row_idx, self._label_indices["entailment"]]),
                            "neutral": float(probs[row_idx, self._label_indices["neutral"]]),
                            "contradiction": float(
                                probs[row_idx, self._label_indices["contradiction"]]
                            ),
                        }
                    )
                )
            return results
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.error("DeBERTa NLI batch inference failed", error=err)
            return [NLIGroundingResult(status="INFERENCE_FAILED", error=err) for _ in pairs]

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

        return self.assess_grounding_batch([(premise, hypothesis)])[0]

    def predict_grounding_score(self, premise: str, hypothesis: str) -> dict[str, float]:
        """
        Calculates NLI probabilities for evidence-evidence comparison.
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

    def predict_grounding_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """
        Batch-evaluate evidence-evidence pairs. If ANY pair fails under strict_fail_closed=True,
        raises NLIGroundingError for the entire batch rather than returning partial results.
        """
        results = self.assess_grounding_batch(pairs)
        parsed: list[dict[str, float]] = []
        for idx, res in enumerate(results):
            if res.status != "OK":
                if self.strict_fail_closed:
                    raise NLIGroundingError(
                        f"NLI batch pair {idx} failed ({res.status}): {res.error}"
                    )
                parsed.append({"entailment": 0.0, "neutral": 0.0, "contradiction": 1.0})
            else:
                parsed.append(
                    {
                        "entailment": res.entailment,
                        "neutral": res.neutral,
                        "contradiction": res.contradiction,
                    }
                )
        return parsed
