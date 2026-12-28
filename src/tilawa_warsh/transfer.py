"""Warm-start a 48-class Warsh Tilawa v6 Lite encoder from the public Hafs v6 checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch

from .alphabet import VOCAB_SIZE
from .v6_stream_model import StreamConfig, TilawaV6Stream

HAFS_VOCAB_SIZE = 45
DEFAULT_HAFS_CKPT = Path("/tmp/tilawa-ckpts/tilawa-v6-lite-fp32-2.pt")


def warsh_stream_config() -> StreamConfig:
    return StreamConfig(
        tier="lite",
        vocab_size=VOCAB_SIZE,
        inventory_id="tilawa-warsh-v1-48",
        feature_dim=80,
        chunk_size=16,
        left_context_frames=128,
        right_context_frames=0,
        dropout=0.1,
    )


def build_warsh_stream_model() -> TilawaV6Stream:
    return TilawaV6Stream(warsh_stream_config())


def load_hafs_checkpoint(path: Path) -> Dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Unexpected Hafs checkpoint structure at {path}")
    return ckpt


def init_warsh_from_hafs_v6(
    model: TilawaV6Stream,
    ckpt_path: Path = DEFAULT_HAFS_CKPT,
) -> Tuple[int, int]:
    """Copy the Hafs v6 Lite encoder and CTC classes 0..44; leave Warsh IDs 45..47 freshly initialized."""
    ckpt = load_hafs_checkpoint(ckpt_path)
    src = ckpt["model"]
    dst = model.state_dict()
    loaded = 0
    partial = 0
    new_state = {}
    for key, tensor in dst.items():
        if key not in src:
            raise KeyError(f"Hafs checkpoint missing key {key}")
        src_t = src[key]
        if src_t.shape == tensor.shape:
            new_state[key] = src_t
            loaded += 1
        elif key in ("head_stream_phonemes.weight", "head_stream_phonemes.bias"):
            if src_t.shape[0] != HAFS_VOCAB_SIZE or tensor.shape[0] != VOCAB_SIZE:
                raise ValueError(f"Unexpected CTC head shapes for {key}: src={tuple(src_t.shape)} dst={tuple(tensor.shape)}")
            adapted = tensor.clone()
            adapted[:HAFS_VOCAB_SIZE].copy_(src_t)
            new_state[key] = adapted
            partial += 1
        else:
            raise ValueError(f"Shape mismatch for {key}: src={tuple(src_t.shape)} dst={tuple(tensor.shape)}")
    model.load_state_dict(new_state, strict=True)
    return loaded, partial
