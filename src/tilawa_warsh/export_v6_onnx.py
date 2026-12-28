"""Export the fine-tuned Warsh Tilawa v6 Lite streaming encoder to FP32 and INT8 ONNX."""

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
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from .alphabet import TILAWA_WARSH_V1_48_TOKENS, VOCAB_SIZE
from .eval_warsh import load_trained_model
from .v6_stream_model import STREAMING_PAD

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StreamStepExport(nn.Module):
    def __init__(self, model, chunk: int = 16, left: int = 128, right: int = 0) -> None:
        super().__init__()
        self.m = model
        self.chunk = chunk
        self.left = left
        self.right = right

    def forward(self, fbank: torch.Tensor, *states: torch.Tensor):
        heads, new_states = self.m.streaming_step(
            fbank, list(states), chunk=self.chunk, left=self.left, right=self.right
        )
        return (
            heads["stream_phonemes"],
            heads["vad_probs"],
            torch.sigmoid(heads["prosody_holds"]),
            torch.sigmoid(heads["signal_quality"]),
            *new_states,
        )


def export_warsh_v6_onnx(ckpt_path: Path, out_dir: Path, chunk: int = 16, left: int = 128, right: int = 0) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_trained_model(ckpt_path)
    model.set_streaming_eval(chunk, left)
    wrapper = StreamStepExport(model, chunk=chunk, left=left, right=right).eval()

    init_states = model.get_init_states(batch_size=1, left=left, device="cpu")
    win_10 = (chunk + right) * 2 + STREAMING_PAD
    dummy_x = torch.randn(1, win_10, 80)
    state_in = [f"state_in_{i}" for i in range(len(init_states))]
    state_out = [f"state_out_{i}" for i in range(len(init_states))]
    input_names = ["fbank", *state_in]
    output_names = ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality", *state_out]

    fp32_path = out_dir / "tilawa-warsh-v1-fp32.onnx"
    int8_path = out_dir / "tilawa-warsh-v1-int8.onnx"

    export_kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
    )
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, (dummy_x, *init_states), str(fp32_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy_x, *init_states), str(fp32_path), **export_kwargs)

    onnx.checker.check_model(onnx.load(str(fp32_path)))
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    feeds = {"fbank": dummy_x.numpy().astype(np.float32)}
    for i, st in enumerate(init_states):
        feeds[f"state_in_{i}"] = st.numpy()

    with torch.no_grad():
        pt_outs = wrapper(dummy_x, *init_states)
    pt_phon = pt_outs[0].numpy()

    t0 = time.perf_counter()
    fp32_outs = sess_fp32.run(None, feeds)
    fp32_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    int8_outs = sess_int8.run(None, feeds)
    int8_ms = (time.perf_counter() - t1) * 1000.0

    fp32_phon = fp32_outs[0]
    int8_phon = int8_outs[0]
    assert fp32_phon.shape == pt_phon.shape == int8_phon.shape
    assert fp32_phon.shape[-1] == VOCAB_SIZE
    pt_vs_fp32 = float(np.max(np.abs(pt_phon - fp32_phon)))
    fp32_vs_int8 = float(np.mean(np.abs(fp32_phon - int8_phon)))
    top1 = float(np.mean(fp32_phon.argmax(-1) == int8_phon.argmax(-1)))

    # One streaming chunk covers 320 ms of committed audio (16 * 20 ms).
    chunk_audio_s = (chunk * 20) / 1000.0
    manifest = {
        "schema": "tilawa.v6.stream/1",
        "id": "tilawa-warsh-v1-int8",
        "inventory": "tilawa-warsh-v1-48",
        "vocabSize": VOCAB_SIZE,
        "tokens": TILAWA_WARSH_V1_48_TOKENS,
        "sampleRate": 16000,
        "frameMs": 40,
        "auxFrameMs": 20,
        "chunkFrames20ms": chunk,
        "leftContextFrames20ms": left,
        "rightContextFrames20ms": right,
        "inputWindow10ms": win_10,
        "stride10ms": chunk * 2,
        "inputNames": input_names,
        "outputNames": output_names,
        "heads": {
            "stream_phonemes": ["B", chunk // 2, VOCAB_SIZE],
            "vad_probs": ["B", chunk, 3],
            "prosody_holds": ["B", chunk, 3],
            "signal_quality": ["B", chunk // 2, 2],
        },
        "artifacts": {
            "fp32": {"path": fp32_path.name, "bytes": fp32_path.stat().st_size, "sha256": sha256_file(fp32_path)},
            "int8": {"path": int8_path.name, "bytes": int8_path.stat().st_size, "sha256": sha256_file(int8_path)},
        },
        "parity": {
            "pt_vs_fp32_max_abs_diff": pt_vs_fp32,
            "fp32_vs_int8_mean_abs_diff": fp32_vs_int8,
            "fp32_vs_int8_top1_agreement": top1,
            "fp32_chunk_ms": fp32_ms,
            "int8_chunk_ms": int8_ms,
            "int8_rtf": (int8_ms / 1000.0) / chunk_audio_s,
            "n_inputs": len(sess_int8.get_inputs()),
            "n_outputs": len(sess_int8.get_outputs()),
            "stream_phonemes_shape": list(int8_phon.shape),
        },
        "compatibility_note": (
            "Streaming tensor names match @tilawa/core v6 (fbank + state_in_* -> "
            "stream_phonemes/vad_probs/prosody_holds/signal_quality + state_out_*). "
            "stream_phonemes last dim is 48 rather than 45, so the stock Hafs SDK "
            "inventory check must be updated before loading this graph."
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "models")
    args = p.parse_args()
    manifest = export_warsh_v6_onnx(args.ckpt, args.out)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
