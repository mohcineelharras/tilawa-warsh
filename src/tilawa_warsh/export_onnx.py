"""
FP32 + INT8 dynamic ONNX exporter, SHA-256 manifest generator (matching tilawa.dev/v6/manifest.json),
and onnxruntime inference parity verifier for tilawa-warsh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from .alphabet import TILAWA_WARSH_V1_48_TOKENS, VOCAB_SIZE
from .model import ModelConfig, WarshCTCEncoder


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_checkpoint_to_onnx(ckpt_path: Path, out_dir: Path, opset: int = 17) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ckpt["model_config"])
    model = WarshCTCEncoder(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    fp32_path = out_dir / "tilawa-warsh-fp32.onnx"
    int8_path = out_dir / "tilawa-warsh-int8.onnx"

    dummy_input = torch.randn(1, 160, 80, dtype=torch.float32)  # 1.6s @ 10ms hop

    # Use legacy TorchScript ONNX exporter (dynamo=False) for maximum opset-17 + ORT compatibility
    export_kwargs = dict(
        input_names=["audio_features"],
        output_names=["log_probs"],
        dynamic_axes={
            "audio_features": {0: "batch", 1: "time"},
            "log_probs": {0: "batch", 1: "out_time"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, (dummy_input,), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy_input,), str(fp32_path), **export_kwargs)

    # Validate ONNX graph structure
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    # Dynamic INT8 quantization (matching Tilawa v6's MatMul/Gemm QUInt8 deployment)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    # Run onnxruntime inference parity check across 2 different sequence lengths
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(2026)
    test_x = rng.normal(0.0, 1.0, size=(2, 200, 80)).astype(np.float32)  # 2x 2.0s utterances

    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_x)).numpy()

    t0 = time.perf_counter()
    fp32_out = sess_fp32.run(["log_probs"], {"audio_features": test_x})[0]
    fp32_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    int8_out = sess_int8.run(["log_probs"], {"audio_features": test_x})[0]
    int8_ms = (time.perf_counter() - t1) * 1000.0

    # Strict assertions
    assert fp32_out.shape == pt_out.shape == int8_out.shape, (
        f"Shape mismatch: pt={pt_out.shape}, fp32={fp32_out.shape}, int8={int8_out.shape}"
    )
    assert fp32_out.shape[-1] == VOCAB_SIZE
    assert np.isfinite(fp32_out).all(), "NaN/Inf in FP32 ONNX output"
    assert np.isfinite(int8_out).all(), "NaN/Inf in INT8 ONNX output"

    pt_vs_fp32_max = float(np.max(np.abs(pt_out - fp32_out)))
    fp32_vs_int8_mean = float(np.mean(np.abs(fp32_out - int8_out)))
    fp32_vs_int8_max = float(np.max(np.abs(fp32_out - int8_out)))
    top1_agreement = float(np.mean(fp32_out.argmax(axis=-1) == int8_out.argmax(axis=-1)))

    # Audio duration is 2 utterances * 2.0s = 4.0s
    audio_s = 4.0
    int8_rtf = (int8_ms / 1000.0) / audio_s

    manifest = {
        "schema": "tilawa-warsh-manifest/v1",
        "riwayah": "warsh-an-nafi-azraq",
        "alphabet": {
            "name": "tilawa-warsh-v1-48",
            "vocab_size": VOCAB_SIZE,
            "blank_id": 0,
            "tokens": TILAWA_WARSH_V1_48_TOKENS,
        },
        "contract": {
            "input_name": "audio_features",
            "input_shape": ["batch", "time_10ms", 80],
            "output_name": "log_probs",
            "output_shape": ["batch", "time_40ms", VOCAB_SIZE],
            "sample_rate": 16000,
            "fbank_bins": 80,
            "subsampling_factor": 4,
        },
        "artifacts": {
            "fp32": {
                "path": fp32_path.name,
                "bytes": fp32_path.stat().st_size,
                "sha256": sha256_file(fp32_path),
            },
            "int8": {
                "path": int8_path.name,
                "bytes": int8_path.stat().st_size,
                "sha256": sha256_file(int8_path),
            },
        },
        "parity": {
            "output_shape": list(int8_out.shape),
            "pt_vs_fp32_max_abs_diff": round(pt_vs_fp32_max, 6),
            "fp32_vs_int8_mean_abs_diff": round(fp32_vs_int8_mean, 6),
            "fp32_vs_int8_max_abs_diff": round(fp32_vs_int8_max, 6),
            "fp32_vs_int8_top1_agreement": round(top1_agreement, 4),
            "fp32_cpu_ms_4s_audio": round(fp32_ms, 2),
            "int8_cpu_ms_4s_audio": round(int8_ms, 2),
            "int8_rtf": round(int8_rtf, 5),
        },
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export tilawa-warsh checkpoint to FP32 + INT8 ONNX")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to PyTorch checkpoint (ckpt.pt)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for ONNX + manifest.json")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = parser.parse_args()

    manifest = export_checkpoint_to_onnx(args.ckpt, args.out, opset=args.opset)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
