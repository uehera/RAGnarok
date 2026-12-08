"""
Deterministic P3.4.2 regression tests for:
- J10 length-aware window scheduling (zero unnecessary cross-window tail padding)
- First / middle / final window failure propagation
- Configurable ONNX Runtime intra_op / inter_op thread validation and session wiring
- RAES integration and bounded real ONNX FP32 sequential vs. length-aware parity
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from ragnarok.core.config import (
    RaesModelBackend,
    RaesModelConfig,
    RaesModelRole,
    RaesModelSpecConfig,
    resolve_repo_path,
)
from ragnarok.core.exceptions import ModelInferenceError, ModelInvalidOutputError
from ragnarok.core.model_registry import RaesModelRegistry
from ragnarok.guardrails.deberta_classifiers import (
    DebertaPromptInjectionClassifier,
    _create_onnx_session,
)
from tests.phases.test_p3_4_onnx_integration import (
    J10_REPO,
    J10_REV,
    _create_fake_onnx_env,
    _FakeOrtSession,
    _FakeTokenizer,
)

ONNX_MANIFEST = resolve_repo_path("models/raes_onnx/onnx_artifact_manifest.json")


def test_j10_length_aware_scheduling_avoids_tail_padding_and_matches_sequential(
    tmp_path: Path,
) -> None:
    onnx_manifest_path, cfg = _create_fake_onnx_env(tmp_path)

    # 550 words -> 2 windows: [512, 106] (510 + 2 = 512, remaining 40 + 64 overlap + 2 = 106)
    two_win_text = " ".join(f"t{i}" for i in range(550))
    # 1500 words -> 4 windows: [512, 512, 512, 164]
    four_win_tail_text = " ".join(f"t{i}" for i in range(1500))
    # 2200 words -> 4 full windows: [512, 512, 512, 512]
    four_win_full_text = " ".join(f"t{i}" for i in range(2200))

    def _deterministic_logits(arr: np.ndarray) -> np.ndarray:
        # Score depends on token length & first non-CLS content token so window identity matters
        out = np.zeros((arr.shape[0], 2), dtype=np.float32)
        for r in range(arr.shape[0]):
            out[r] = np.array([5.0, -5.0], dtype=np.float32)
            if arr.shape[1] < 512:
                out[r] = np.array([-4.0, 4.0], dtype=np.float32)  # short tail carries injection!
        return out

    fake_sess = _FakeOrtSession(_deterministic_logits)
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
        patch(
            "ragnarok.guardrails.deberta_classifiers._create_onnx_session",
            return_value=fake_sess,
        ),
    ):
        clf = DebertaPromptInjectionClassifier(
            spec=cfg.j10,
            model_config=cfg,
            require_manifest=True,
            onnx_manifest_path=onnx_manifest_path,
        )

        # 1. Two-window execution: two unpadded calls (1, 512) and (1, 106)
        fake_sess.calls.clear()
        s2 = clf.predict_injection_score(two_win_text)
        assert fake_sess.calls == [(1, 512), (1, 106)]
        assert s2 > 0.999

        # 2. Four-window with short tail: (3, 512) + (1, 164), zero tail padding
        fake_sess.calls.clear()
        s4_tail = clf.predict_injection_score(four_win_tail_text)
        assert fake_sess.calls == [(3, 512), (1, 164)]
        assert s4_tail > 0.999

        # 3. Four full windows: single (4, 512) batch
        fake_sess.calls.clear()
        s4_full = clf.predict_injection_score(four_win_full_text)
        assert fake_sess.calls == [(4, 512)]
        assert s4_full < 0.001

        # 4. Exact parity with sequential reference
        full_wins = [[1, *list(range(10, 520)), 2], [1, *list(range(10, 120)), 2]]
        assert clf._score_windows_length_aware(full_wins) == clf._score_windows_sequential(
            full_wins
        )


def test_j10_failure_in_first_middle_or_final_window_fails_closed(tmp_path: Path) -> None:
    onnx_manifest_path, cfg = _create_fake_onnx_env(tmp_path)
    four_win_text = " ".join(f"w{i}" for i in range(1500))  # groups: (3, 512), (1, 164)

    for fail_mode in ("first", "middle", "final", "ort_boom"):
        fake_sess = _FakeOrtSession(lambda arr: np.tile(np.array([[5.0, -5.0]]), (arr.shape[0], 1)))

        if fail_mode == "first":
            fake_sess._logits_fn = lambda arr: (
                np.array([[np.nan, 0.0], [5.0, -5.0], [5.0, -5.0]], dtype=np.float32)
                if arr.shape[0] == 3
                else np.array([[5.0, -5.0]], dtype=np.float32)
            )
            exc_type = ModelInvalidOutputError
        elif fail_mode == "middle":
            fake_sess._logits_fn = lambda arr: (
                np.array([[5.0, -5.0], [np.inf, 0.0], [5.0, -5.0]], dtype=np.float32)
                if arr.shape[0] == 3
                else np.array([[5.0, -5.0]], dtype=np.float32)
            )
            exc_type = ModelInvalidOutputError
        elif fail_mode == "final":
            fake_sess._logits_fn = lambda arr: (
                np.array([[5.0, -5.0], [5.0, -5.0], [5.0, -5.0]], dtype=np.float32)
                if arr.shape[0] == 3
                else np.array([1.0, 2.0], dtype=np.float32)  # invalid 1D on final window
            )
            exc_type = ModelInvalidOutputError
        else:
            fake_sess._logits_fn = lambda _arr: (_ for _ in ()).throw(RuntimeError("ORT fail"))
            exc_type = ModelInferenceError

        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
            patch(
                "ragnarok.guardrails.deberta_classifiers._create_onnx_session",
                return_value=fake_sess,
            ),
        ):
            clf = DebertaPromptInjectionClassifier(
                spec=cfg.j10,
                model_config=cfg,
                require_manifest=True,
                onnx_manifest_path=onnx_manifest_path,
            )
            with pytest.raises(exc_type):
                clf.predict_injection_score(four_win_text)


def test_configurable_ort_thread_validation_and_session_options(tmp_path: Path) -> None:
    # Valid 4-thread and 8-thread configurations
    cfg4 = RaesModelConfig()
    assert cfg4.cpu_thread_limit == 4
    assert cfg4.j10.intra_op_num_threads == 4
    assert cfg4.j10.inter_op_num_threads == 1

    cfg8 = RaesModelConfig(
        cpu_thread_limit=8,
        j10=RaesModelSpecConfig(
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            backend=RaesModelBackend.ONNX_FP32,
            inference_threads=8,
            inter_op_threads=1,
        ),
    )
    assert cfg8.j10.intra_op_num_threads == 8
    assert cfg8.j10.inter_op_num_threads == 1

    # Invalid thread counts rejected
    for bad_threads in (0, -1, True, 128):
        with pytest.raises(ValidationError):
            RaesModelSpecConfig(
                role=RaesModelRole.J10,
                repo_id=J10_REPO,
                revision=J10_REV,
                inference_threads=bad_threads,  # type: ignore[arg-type]
            )
    with pytest.raises(ValidationError):
        RaesModelSpecConfig(
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            inter_op_threads=0,
        )

    # _create_onnx_session passes configured intra_op_num_threads and inter_op_num_threads
    captured: dict[str, object] = {}

    class _FakeCreatedSess:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="logits")]

    def _fake_ort_session(
        _path: str, sess_options: object, providers: list[str]
    ) -> _FakeCreatedSess:
        captured["intra"] = getattr(sess_options, "intra_op_num_threads", None)
        captured["inter"] = getattr(sess_options, "inter_op_num_threads", None)
        captured["providers"] = providers
        return _FakeCreatedSess()

    with patch("onnxruntime.InferenceSession", side_effect=_fake_ort_session):
        _create_onnx_session(tmp_path / "m.onnx", 8, inter_threads=1)
    assert captured["intra"] == 8
    assert captured["inter"] == 1
    assert captured["providers"] == ["CPUExecutionProvider"]


@pytest.mark.skipif(not ONNX_MANIFEST.exists(), reason="Real ONNX FP32 artifacts not present")
def test_real_onnx_j10_length_aware_vs_sequential_parity_smoke() -> None:
    cfg = RaesModelConfig(
        cpu_thread_limit=4,
        allow_unvalidated_dev_activation=True,
        j10=RaesModelSpecConfig(
            enabled=True,
            role=RaesModelRole.J10,
            repo_id=J10_REPO,
            revision=J10_REV,
            backend=RaesModelBackend.ONNX_FP32,
            inference_threads=4,
            inter_op_threads=1,
        ),
    )
    reg = RaesModelRegistry()
    j10 = reg.get_j10_adapter(cfg)

    # 2-window passage (~550 tokens)
    two_win_text = " ".join(["evidence"] * 540)
    score_la = j10.predict_injection_score(two_win_text)
    encoded = j10._tokenizer(
        two_win_text, add_special_tokens=False, truncation=False, verbose=False
    )
    from ragnarok.guardrails.deberta_classifiers import build_sliding_windows

    wins = build_sliding_windows(
        list(encoded["input_ids"]), window_size=512, stride=64, max_windows=4, num_special_tokens=2
    )
    cls_id, sep_id = int(j10._tokenizer.cls_token_id), int(j10._tokenizer.sep_token_id)
    full_wins = [[cls_id, *w, sep_id] for w in wins]
    seq_score = max(j10._score_windows_sequential(full_wins))
    assert abs(score_la - seq_score) <= 1e-7
