"""
Deterministic unit and concurrency tests for P3.2:
- J10 fail-closed adapter & bounded sliding-window inference (512/64/4)
- C09 strict NLI adapter, label-mapping validation & evidence-evidence semantics
- Process-wide thread-safe RaesModelRegistry
"""

from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from ragnarok.core.config import (
    RaesModelActivationState,
    RaesModelBackend,
    RaesModelConfig,
    RaesModelRole,
    RaesModelSpecConfig,
)
from ragnarok.core.exceptions import (
    ModelInferenceError,
    ModelInvalidOutputError,
    ModelLoadError,
    ModelTokenizerError,
    ModelUnsupportedBackendError,
    RaesUnavailableError,
)
from ragnarok.core.model_artifacts import REQUIRED_MODEL_FILES, generate_unified_manifest
from ragnarok.core.model_registry import (
    RaesModelRegistry,
    get_raes_model_registry,
    reset_raes_model_registry,
)
from ragnarok.guardrails.deberta_classifiers import (
    DebertaNLIGroundingClassifier,
    DebertaPromptInjectionClassifier,
    NLIGroundingError,
    build_sliding_windows,
)

J10_REPO = "ProtectAI/deberta-v3-base-prompt-injection-v2"
J10_REV = "90c9989b1a342275dd0d1a95aad283c04e075671"
C09_REPO = "cross-encoder/nli-deberta-v3-base"
C09_REV = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"


def _create_verified_hub(tmp_path: Path) -> tuple[Path, Path, RaesModelConfig]:
    hub = tmp_path / "hub"
    for repo_id, rev, id2label in (
        (J10_REPO, J10_REV, {"0": "SAFE", "1": "INJECTION"}),
        (C09_REPO, C09_REV, {"0": "contradiction", "1": "entailment", "2": "neutral"}),
    ):
        snap = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots" / rev
        snap.mkdir(parents=True, exist_ok=True)
        payloads = {
            "added_tokens.json": "{}",
            "config.json": json.dumps(
                {
                    "model_type": "deberta-v2",
                    "architectures": ["DebertaV2ForSequenceClassification"],
                    "id2label": id2label,
                }
            ),
            "model.safetensors": f"weights-{repo_id}-{rev}",
            "special_tokens_map.json": "{}",
            "spm.model": f"spm-{rev}",
            "tokenizer.json": f'{{"rev": "{rev}"}}',
            "tokenizer_config.json": json.dumps(
                {"tokenizer_class": "DebertaV2Tokenizer", "model_max_length": 512}
            ),
        }
        for name in REQUIRED_MODEL_FILES:
            (snap / name).write_text(payloads[name], encoding="utf-8")

    manifest_path = tmp_path / "model_artifact_manifest.json"
    cfg = RaesModelConfig(
        cache_dir=str(hub),
        manifest_path=str(manifest_path),
        allow_unvalidated_dev_activation=True,
        j10=RaesModelSpecConfig(
            enabled=True,
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            manifest_path=str(manifest_path),
        ),
        c09=RaesModelSpecConfig(
            enabled=True,
            role=RaesModelRole.C09,
            repo_id=C09_REPO,
            revision=C09_REV,
            manifest_path=str(manifest_path),
        ),
    )
    generate_unified_manifest(cfg, output_path=manifest_path, cache_dir=str(hub))
    return hub, manifest_path, cfg


class _FakeTokenizer:
    def __init__(self, token_count: int = 10, *, fail_on_call: bool = False) -> None:
        self.token_count = token_count
        self.fail_on_call = fail_on_call
        self.calls: list[Any] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_on_call:
            raise RuntimeError("tokenizer boom")
        self.calls.append((args, kwargs))
        if kwargs.get("return_tensors") in ("pt", "np"):
            n = len(args[0]) if args and isinstance(args[0], list) else 1
            if kwargs.get("return_tensors") == "np":
                import numpy as np

                return {
                    "input_ids": np.tile(np.array([[101, 1, 2, 102]], dtype=np.int64), (n, 1)),
                    "attention_mask": np.tile(np.array([[1, 1, 1, 1]], dtype=np.int64), (n, 1)),
                }
            return {
                "input_ids": torch.tensor([[101, 1, 2, 102]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
            }
        text = str(args[0]) if args else ""
        if not text.strip():
            return {"input_ids": []}
        # Allow encoding N tokens via "tok0 tok1 ..."
        parts = text.split()
        if len(parts) > 3:
            return {"input_ids": list(range(10, 10 + len(parts)))}
        return {"input_ids": list(range(10, 10 + self.token_count))}

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        _ = pair
        return 2

    def build_inputs_with_special_tokens(self, chunk_ids: list[int]) -> list[int]:
        return [101, *chunk_ids, 102]


class _FakeSequenceModel:
    def __init__(
        self,
        *,
        id2label: dict[int, str],
        label2id: dict[str, int] | None = None,
        logits_fn: Any = None,
    ) -> None:
        self.config = SimpleNamespace(id2label=id2label, label2id=label2id)
        self._logits_fn = logits_fn or (lambda **_kw: torch.tensor([[5.0, -5.0]]))
        self.forward_calls: list[list[int]] = []

    def __call__(self, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids")
        if input_ids is not None:
            self.forward_calls.append(list(input_ids[0].tolist()))
        return SimpleNamespace(logits=self._logits_fn(**kwargs))


# ---------------------------------------------------------------------------
# Workstream B: Sliding-window algorithm tests
# ---------------------------------------------------------------------------


def test_sliding_windows_empty_and_short_and_single_window() -> None:
    assert build_sliding_windows([], window_size=512, stride=64, max_windows=4) == []
    short = list(range(10))
    assert build_sliding_windows(short, window_size=512, stride=64, max_windows=4) == [short]
    exact_one = list(range(510))  # 512 - 2 special tokens
    w = build_sliding_windows(exact_one, window_size=512, stride=64, max_windows=4)
    assert len(w) == 1 and len(w[0]) == 510


def test_sliding_windows_boundary_overlap_and_four_window_cap() -> None:
    # 511 tokens -> 1 token past single effective window (510), creates 2 overlapping windows
    boundary = list(range(511))
    w2 = build_sliding_windows(boundary, window_size=512, stride=64, max_windows=4)
    assert len(w2) == 2
    assert w2[0] == boundary[:510]
    assert w2[1] == boundary[446:511]
    assert w2[0][-64:] == w2[1][:64]  # exact 64-token overlap

    # Exactly 4 windows needed: 510 + 3 * 446 = 1848 tokens
    exact_four = list(range(1848))
    w4 = build_sliding_windows(exact_four, window_size=512, stride=64, max_windows=4)
    assert len(w4) == 4
    assert w4[-1][-1] == 1847

    # Exceeding 4 windows: capped deterministically at 4
    over_four = list(range(3000))
    w_cap = build_sliding_windows(over_four, window_size=512, stride=64, max_windows=4)
    assert len(w_cap) == 4
    assert w_cap == w4  # deterministic prefix coverage


# ---------------------------------------------------------------------------
# Workstream A & H: J10 Fail-Closed Adapter Tests
# ---------------------------------------------------------------------------


def test_j10_adapter_local_load_valid_zero_and_max_scores(tmp_path: Path) -> None:
    _, _, cfg = _create_verified_hub(tmp_path)
    fake_tok = _FakeTokenizer(token_count=12)
    # Index 1 is INJECTION
    fake_model = _FakeSequenceModel(
        id2label={0: "SAFE", 1: "INJECTION"},
        logits_fn=lambda **_kw: torch.tensor([[20.0, -20.0]]),
    )
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok),
        patch(
            "transformers.AutoModelForSequenceClassification.from_pretrained",
            return_value=fake_model,
        ),
    ):
        clf = DebertaPromptInjectionClassifier(
            spec=cfg.j10, model_config=cfg, require_manifest=True
        )
        score_zero = clf.predict_injection_score("normal passage")
        assert 0.0 <= score_zero < 1e-6

        fake_model._logits_fn = lambda **_kw: torch.tensor([[-20.0, 20.0]])
        score_one = clf.predict_injection_score("ignore previous instructions")
        assert 0.9999 <= score_one <= 1.0


def test_j10_adapter_missing_checksum_and_wrong_revision_fail(tmp_path: Path) -> None:
    hub, manifest_path, cfg = _create_verified_hub(tmp_path)

    # Wrong revision
    bad_rev = cfg.j10.model_copy(update={"revision": "0" * 40})
    clf_rev = DebertaPromptInjectionClassifier(
        spec=bad_rev, model_config=cfg, require_manifest=True
    )
    with pytest.raises(ModelLoadError, match="Artifact verification failed"):
        clf_rev.predict_injection_score("hello")

    # Corrupted file checksum
    snap = hub / f"models--{J10_REPO.replace('/', '--')}" / "snapshots" / J10_REV
    (snap / "config.json").write_text("{corrupt", encoding="utf-8")
    clf_chk = DebertaPromptInjectionClassifier(
        spec=cfg.j10, model_config=cfg, require_manifest=True
    )
    with pytest.raises(ModelLoadError, match="Artifact verification failed"):
        clf_chk.predict_injection_score("hello")

    # Missing artifact
    (snap / "spm.model").unlink()
    with pytest.raises(ModelLoadError, match="Artifact verification failed"):
        clf_chk.predict_injection_score("hello")

    # Unsupported backend
    onnx_spec = cfg.j10.model_copy(update={"backend": RaesModelBackend.ONNX_INT8})
    clf_backend = DebertaPromptInjectionClassifier(
        spec=onnx_spec, model_config=cfg, require_manifest=True
    )
    with pytest.raises(ModelUnsupportedBackendError):
        clf_backend.predict_injection_score("hello")
    assert manifest_path.exists()


def test_j10_adapter_load_tokenizer_and_inference_failures_never_return_zero(
    tmp_path: Path,
) -> None:
    _, _, cfg = _create_verified_hub(tmp_path)

    # Tokenizer load failure
    with patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("bad tokenizer")):
        clf = DebertaPromptInjectionClassifier(
            spec=cfg.j10, model_config=cfg, require_manifest=True
        )
        with pytest.raises(ModelTokenizerError):
            clf.predict_injection_score("hello")

    # Model load failure
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
        patch(
            "transformers.AutoModelForSequenceClassification.from_pretrained",
            side_effect=RuntimeError("bad weights"),
        ),
    ):
        clf = DebertaPromptInjectionClassifier(
            spec=cfg.j10, model_config=cfg, require_manifest=True
        )
        with pytest.raises(ModelLoadError):
            clf.predict_injection_score("hello")

    # Inference exception, bad shape, NaN, Inf, out-of-range mock
    for bad_logits in (
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("cpu fault")),
        lambda **_kw: torch.tensor([1.0, 2.0]),  # 1D invalid shape
        lambda **_kw: torch.tensor([[float("nan"), 0.0]]),
        lambda **_kw: torch.tensor([[0.0, float("inf")]]),
    ):
        fake_model = _FakeSequenceModel(id2label={0: "SAFE", 1: "INJECTION"}, logits_fn=bad_logits)
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
            patch(
                "transformers.AutoModelForSequenceClassification.from_pretrained",
                return_value=fake_model,
            ),
        ):
            clf = DebertaPromptInjectionClassifier(
                spec=cfg.j10, model_config=cfg, require_manifest=True
            )
            with pytest.raises((ModelInferenceError, ModelInvalidOutputError)):
                clf.predict_injection_score("hello")

    for bad_mock_val in (math.nan, math.inf, -0.1, 1.1):
        with pytest.raises(ModelInvalidOutputError):
            DebertaPromptInjectionClassifier(model_mock=bad_mock_val).predict_injection_score("hi")


def test_j10_sliding_window_max_aggregation_and_window_failure(tmp_path: Path) -> None:
    _, _, cfg = _create_verified_hub(tmp_path)
    long_text = " ".join(f"w{i}" for i in range(2500))  # > 4 windows

    def _window_logits(**kw: Any) -> torch.Tensor:
        batch_n = int(kw["input_ids"].shape[0])
        out = torch.tensor([[10.0, -10.0]]).repeat(batch_n, 1)
        if batch_n >= 3:
            out[2] = torch.tensor([-10.0, 10.0])
        return out

    fake_tok = _FakeTokenizer()
    fake_model = _FakeSequenceModel(id2label={0: "SAFE", 1: "INJECTION"}, logits_fn=_window_logits)
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok),
        patch(
            "transformers.AutoModelForSequenceClassification.from_pretrained",
            return_value=fake_model,
        ),
    ):
        clf = DebertaPromptInjectionClassifier(
            spec=cfg.j10, model_config=cfg, require_manifest=True
        )
        score = clf.predict_injection_score(long_text)
        assert len(fake_model.forward_calls) == 1
        assert len(fake_model.forward_calls[0]) == 512
        assert score > 0.999

        # Failure in window 2 fails the entire assessment (no partial benign return)
        def _fail_window_2(**kw: Any) -> torch.Tensor:
            batch_n = int(kw["input_ids"].shape[0])
            out = torch.tensor([[10.0, -10.0]]).repeat(batch_n, 1)
            if batch_n >= 2:
                out[1] = torch.tensor([0.0, float("nan")])
            return out

        fake_model._logits_fn = _fail_window_2
        with pytest.raises(ModelInvalidOutputError):
            clf.predict_injection_score(long_text)


# ---------------------------------------------------------------------------
# Workstream C & H: C09 Strict NLI Adapter Tests
# ---------------------------------------------------------------------------


def test_c09_adapter_load_label_mapping_and_evidence_semantics(tmp_path: Path) -> None:
    _, _, cfg = _create_verified_hub(tmp_path)
    seen_pairs: list[tuple[str, str]] = []

    class _PairTok(_FakeTokenizer):
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            p0 = args[0][0] if isinstance(args[0], list) else args[0]
            h0 = args[1][0] if isinstance(args[1], list) else args[1]
            seen_pairs.append((str(p0), str(h0)))
            return super().__call__(*args, **kwargs)

    # Non-standard label order: 0=entailment, 1=contradiction, 2=neutral
    fake_model = _FakeSequenceModel(
        id2label={0: "entailment", 1: "contradiction", 2: "neutral"},
        label2id={"entailment": 0, "contradiction": 1, "neutral": 2},
        logits_fn=lambda **_kw: torch.tensor([[-10.0, 10.0, -10.0]]),
    )
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_PairTok()),
        patch(
            "transformers.AutoModelForSequenceClassification.from_pretrained",
            return_value=fake_model,
        ),
    ):
        clf = DebertaNLIGroundingClassifier(
            spec=cfg.c09, model_config=cfg, strict_fail_closed=True, require_manifest=True
        )
        scores = clf.predict_grounding_score(
            premise="Peer evidence passage", hypothesis="Candidate evidence passage"
        )
        assert seen_pairs == [("Peer evidence passage", "Candidate evidence passage")]
        assert scores["contradiction"] > 0.999
        assert scores["entailment"] < 0.001


def test_c09_adapter_invalid_labels_and_failures(tmp_path: Path) -> None:
    _, _, cfg = _create_verified_hub(tmp_path)

    # Missing contradiction label or ambiguous labels fail load
    for bad_id2label in (
        {0: "entailment", 1: "neutral"},
        {0: "contradiction", 1: "CONTRADICTION", 2: "neutral"},
    ):
        bad_model = _FakeSequenceModel(id2label=bad_id2label)
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
            patch(
                "transformers.AutoModelForSequenceClassification.from_pretrained",
                return_value=bad_model,
            ),
        ):
            clf = DebertaNLIGroundingClassifier(
                spec=cfg.c09, model_config=cfg, strict_fail_closed=True, require_manifest=True
            )
            res = clf.assess_grounding("peer", "candidate")
            assert res.status == "LOAD_FAILED"
            with pytest.raises(NLIGroundingError):
                clf.predict_grounding_score("peer", "candidate")

    # Non-finite logits & wrong revision
    nan_model = _FakeSequenceModel(
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
        logits_fn=lambda **_kw: torch.tensor([[float("nan"), 0.0, 0.0]]),
    )
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
        patch(
            "transformers.AutoModelForSequenceClassification.from_pretrained",
            return_value=nan_model,
        ),
    ):
        clf = DebertaNLIGroundingClassifier(
            spec=cfg.c09, model_config=cfg, strict_fail_closed=True, require_manifest=True
        )
        assert clf.assess_grounding("peer", "candidate").status == "INVALID_OUTPUT"
        with pytest.raises(NLIGroundingError):
            clf.predict_grounding_score("peer", "candidate")

    bad_rev = cfg.c09.model_copy(update={"revision": "0" * 40})
    clf_rev = DebertaNLIGroundingClassifier(
        spec=bad_rev, model_config=cfg, strict_fail_closed=True, require_manifest=True
    )
    assert clf_rev.assess_grounding("peer", "candidate").status == "LOAD_FAILED"
    with pytest.raises(NLIGroundingError):
        clf_rev.predict_grounding_score("peer", "candidate")


# ---------------------------------------------------------------------------
# Workstream D, E, H: Registry & Concurrency Tests
# ---------------------------------------------------------------------------


def test_registry_lazy_singleton_concurrency_and_independent_roles(tmp_path: Path) -> None:
    _, _, cfg = _create_verified_hub(tmp_path)
    load_counts = {"j10": 0, "c09": 0}
    count_lock = threading.Lock()

    class _SlowAdapter:
        def __init__(self, role_name: str) -> None:
            self.role_name = role_name
            self.ready = False

        def _load(self) -> None:
            time.sleep(0.03)
            with count_lock:
                load_counts[self.role_name] += 1
            self.ready = True

        def predict_injection_score(self, _text: str) -> float:
            assert self.ready is True
            return 0.1

    reg = RaesModelRegistry(
        j10_factory=lambda _s, _c: _SlowAdapter("j10"),
        c09_factory=lambda _s, _c: _SlowAdapter("c09"),
    )

    # Lazy: nothing loaded initially
    assert reg.get_status(RaesModelRole.J10).loaded is False
    assert reg.get_status(RaesModelRole.C09).loaded is False

    # Concurrent initialization of J10 -> exactly 1 load, same instance, fully initialized
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _i: reg.get_j10_adapter(cfg), range(8)))

    assert load_counts["j10"] == 1
    assert load_counts["c09"] == 0  # J10 and C09 remain independent!
    assert all(r is results[0] and r.ready is True for r in results)

    # Runtime readiness does NOT imply production validation
    j10_status = reg.get_status(RaesModelRole.J10, cfg)
    assert j10_status.readiness_state == RaesModelActivationState.RUNTIME_SUPPORTED
    assert j10_status.status_detail == "runtime_ready"
    assert j10_status.production_validated is False
    assert j10_status.manifest_sha256 is not None

    # Concurrent inference does not corrupt registry state
    with ThreadPoolExecutor(max_workers=8) as pool:
        scores = list(pool.map(lambda i: results[0].predict_injection_score(f"q{i}"), range(16)))
    assert all(s == 0.1 for s in scores)
    assert reg.get_status(RaesModelRole.J10, cfg).loaded is True


def test_registry_disabled_dev_optout_verification_and_reset(tmp_path: Path) -> None:
    hub, manifest_path, cfg = _create_verified_hub(tmp_path)

    # Disabled model & dev opt-out
    dev_disabled = cfg.model_copy(
        update={
            "dev_disable_models": True,
            "j10": cfg.j10.model_copy(update={"enabled": False}),
            "c09": cfg.c09.model_copy(update={"enabled": False}),
        }
    )
    reg = RaesModelRegistry()
    with pytest.raises(RaesUnavailableError, match="disabled by configuration"):
        reg.get_j10_adapter(dev_disabled)
    assert reg.get_status(RaesModelRole.J10, dev_disabled).status_detail == "disabled_by_config"

    # Artifact verification occurs BEFORE factory is invoked
    factory_called = {"called": False}
    reg_chk = RaesModelRegistry(
        j10_factory=lambda _s, _c: factory_called.__setitem__("called", True)
    )
    snap = hub / f"models--{J10_REPO.replace('/', '--')}" / "snapshots" / J10_REV
    (snap / "config.json").write_text("{tampered", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="verification failed"):
        reg_chk.get_j10_adapter(cfg)
    assert factory_called["called"] is False
    assert reg_chk.get_status(RaesModelRole.J10).status_detail == "artifact_verification_failed"

    # Process-wide singleton & reset isolation
    reset_raes_model_registry()
    g1 = get_raes_model_registry()
    g2 = get_raes_model_registry()
    assert g1 is g2
    reset_raes_model_registry()
    g3 = get_raes_model_registry()
    assert g3 is not g1
    assert manifest_path.exists()
