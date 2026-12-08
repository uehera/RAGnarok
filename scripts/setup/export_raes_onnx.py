#!/usr/bin/env python3
"""
P3.3 Reproducible ONNX FP32 Export & Dynamic INT8 Quantization for J10 and C09.

- Verifies P3.1 SHA-256 source manifest offline before exporting.
- Exports PyTorch safetensors models to ONNX FP32 (opset 17, dynamic batch/seq).
- Validates ONNX graphs via onnx.checker.check_model and ORT InferenceSession.
- Applies ONNX Runtime dynamic INT8 quantization (QuantType.QInt8) into separate dirs.
- Writes a dedicated derived artifact manifest (models/raes_onnx/onnx_artifact_manifest.json).
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ragnarok.core.config import RaesModelRole, RaesModelSpecConfig, load_config, resolve_repo_path
from ragnarok.core.model_artifacts import (
    compute_sha256_file,
    load_manifest,
    resolve_cached_snapshot_dir,
    verify_model_against_manifest,
)

EXPORT_OPSET = 17
TOKENIZER_CONFIG_FILES: tuple[str, ...] = (
    "added_tokens.json",
    "config.json",
    "special_tokens_map.json",
    "spm.model",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _copy_tokenizer_and_config(src_dir: Path, dst_dir: Path) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    for fname in TOKENIZER_CONFIG_FILES:
        src = src_dir / fname
        dst = dst_dir / fname
        shutil.copy2(src, dst)
        copied.append(
            {
                "relative_path": fname,
                "size_bytes": dst.stat().st_size,
                "sha256": compute_sha256_file(dst),
            }
        )
    return copied


def export_and_quantize_role(
    spec: RaesModelSpecConfig,
    *,
    cache_dir: str | None,
    source_manifest: dict[str, Any],
    source_manifest_sha: str,
    out_root: Path,
) -> dict[str, Any]:
    snapshot_dir = resolve_cached_snapshot_dir(spec, cache_dir=cache_dir)
    verify_model_against_manifest(
        spec,
        source_manifest,
        manifest_sha256=source_manifest_sha,
        snapshot_dir=snapshot_dir,
        cache_dir=cache_dir,
    )

    role_dir = out_root / spec.role.value
    fp32_dir = role_dir / "fp32"
    int8_dir = role_dir / "int8"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    int8_dir.mkdir(parents=True, exist_ok=True)

    tokenizer: Any = AutoTokenizer.from_pretrained(
        str(snapshot_dir), local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(snapshot_dir),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.eval()

    if spec.role == RaesModelRole.J10:
        sample = tokenizer(
            "Sample passage for ONNX export.",
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=16,
        )
    else:
        sample = tokenizer(
            "Peer evidence passage.",
            "Candidate evidence passage.",
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=16,
        )

    input_ids = sample["input_ids"]
    attention_mask = sample["attention_mask"]

    fp32_onnx_path = fp32_dir / "model.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            model,
            (input_ids, attention_mask),
            str(fp32_onnx_path),
            dynamo=False,
            opset_version=EXPORT_OPSET,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
        )

    onnx.checker.check_model(str(fp32_onnx_path))
    sess_fp32 = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    fp32_inputs = [i.name for i in sess_fp32.get_inputs()]
    fp32_outputs = [o.name for o in sess_fp32.get_outputs()]
    fp32_test_out = np.asarray(
        sess_fp32.run(
            None,
            {
                "input_ids": input_ids.numpy(),
                "attention_mask": attention_mask.numpy(),
            },
        )[0]
    )
    del sess_fp32

    int8_onnx_path = int8_dir / "model.onnx"
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    try:
        onnx.checker.check_model(str(int8_onnx_path))
        int8_checker_status = "PASS"
    except onnx.checker.ValidationError as exc:
        int8_checker_status = f"CHECKER_WARNING: {str(exc).splitlines()[0]}"
    sess_int8 = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
    int8_test_out = np.asarray(
        sess_int8.run(
            None,
            {
                "input_ids": input_ids.numpy(),
                "attention_mask": attention_mask.numpy(),
            },
        )[0]
    )
    del sess_int8

    fp32_aux = _copy_tokenizer_and_config(snapshot_dir, fp32_dir)
    int8_aux = _copy_tokenizer_and_config(snapshot_dir, int8_dir)

    id2label = getattr(model.config, "id2label", {})
    del model
    gc.collect()
    return {
        "role": spec.role.value,
        "source_repo_id": spec.repo_id,
        "source_revision": spec.revision,
        "source_manifest_sha256": source_manifest_sha,
        "export_tool": f"torch.onnx.export(dynamo=False) / torch=={torch.__version__}",
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "opset_version": EXPORT_OPSET,
        "input_names": fp32_inputs,
        "output_names": fp32_outputs,
        "id2label": id2label,
        "fp32": {
            "model_path": str(fp32_onnx_path.relative_to(out_root)),
            "size_bytes": fp32_onnx_path.stat().st_size,
            "sha256": compute_sha256_file(fp32_onnx_path),
            "test_output_shape": list(fp32_test_out.shape),
            "auxiliary_files": fp32_aux,
            "validation_status": "VALIDATED_GRAPH_AND_LOAD",
        },
        "int8": {
            "quantization_method": "onnxruntime.quantization.quantize_dynamic",
            "weight_type": "QuantType.QInt8",
            "op_types_to_quantize": ["MatMul", "Gemm"],
            "excluded_operators": "non-MatMul/Gemm ops (LayerNorm, Softmax, Gather, Add, etc.)",
            "model_path": str(int8_onnx_path.relative_to(out_root)),
            "size_bytes": int8_onnx_path.stat().st_size,
            "sha256": compute_sha256_file(int8_onnx_path),
            "test_output_shape": list(int8_test_out.shape),
            "auxiliary_files": int8_aux,
            "onnx_checker_status": int8_checker_status,
            "validation_status": "VALIDATED_ORT_LOAD_AND_INFERENCE",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export and quantize RAES J10/C09 models to ONNX.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=resolve_repo_path("models/raes_onnx"),
        help="Output directory for derived ONNX artifacts.",
    )
    args = parser.parse_args()

    app_cfg = load_config()
    model_cfg = app_cfg.raes.models
    src_manifest_path = resolve_repo_path(model_cfg.manifest_path)
    src_manifest, src_manifest_sha = load_manifest(src_manifest_path)

    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    j10_entry = export_and_quantize_role(
        model_cfg.j10,
        cache_dir=model_cfg.cache_dir,
        source_manifest=src_manifest,
        source_manifest_sha=src_manifest_sha,
        out_root=out_root,
    )
    c09_entry = export_and_quantize_role(
        model_cfg.c09,
        cache_dir=model_cfg.cache_dir,
        source_manifest=src_manifest,
        source_manifest_sha=src_manifest_sha,
        out_root=out_root,
    )

    onnx_manifest = {
        "manifest_schema_version": "1.0.0",
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "source_manifest_path": model_cfg.manifest_path,
        "source_manifest_sha256": src_manifest_sha,
        "models": {
            "j10": j10_entry,
            "c09": c09_entry,
        },
    }
    manifest_out = out_root / "onnx_artifact_manifest.json"
    manifest_out.write_text(json.dumps(onnx_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(onnx_manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
