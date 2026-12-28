"""
Streaming-compatible PyTorch CTC acoustic encoder for Warsh 'an Nafi' (tilawa-warsh-v1-48).

Exact @tilawa/core ONNX tensor contract:
  - Input : audio_features  float32 [B, T, 80]   (10 ms Kaldi log-mel fbank)
  - Output: log_probs       float32 [B, T', 48]  (40 ms frame rate via 4x causal subsampling)

Architecture presets:
  - "smoke": ~0.40M params — runs full CTC training + INT8 ONNX export in <20s on CPU (10 GB RAM)
  - "lite" : ~24.8M params — matches Tilawa v6 Lite (~23.35M) capacity for Modal A100/H100 training
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .alphabet import VOCAB_SIZE


@dataclass(frozen=True)
class ModelConfig:
    preset: Literal["smoke", "lite"] = "smoke"
    input_dim: int = 80
    vocab_size: int = VOCAB_SIZE  # 48
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    ffn_dim: int = 256
    conv_kernel_size: int = 7
    dropout: float = 0.05

    @classmethod
    def from_preset(cls, preset: Literal["smoke", "lite"]) -> "ModelConfig":
        if preset == "smoke":
            return cls(
                preset="smoke",
                d_model=128,
                num_layers=2,
                num_heads=4,
                ffn_dim=256,
                conv_kernel_size=7,
                dropout=0.05,
            )
        if preset == "lite":
            return cls(
                preset="lite",
                d_model=320,
                num_layers=10,
                num_heads=5,
                ffn_dim=1280,
                conv_kernel_size=15,
                dropout=0.1,
            )
        raise ValueError(f"Unknown model preset: {preset!r}")

    def to_dict(self) -> Dict:
        return asdict(self)


class CausalConvSubsampling4x(nn.Module):
    """4x time subsampling (10 ms -> 40 ms) using two stride-2 Conv1d layers."""

    def __init__(self, input_dim: int, d_model: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, d_model, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 80] -> [B, 80, T]
        h = x.transpose(1, 2)
        h = F.silu(self.conv1(h))
        h = F.silu(self.conv2(h))
        return self.norm(h.transpose(1, 2))

    @staticmethod
    def output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
        # Conv1d(k=3, s=2, p=1) output length = floor((L + 2*1 - 3)/2) + 1 = (L + 1) // 2
        l1 = torch.div(input_lengths + 1, 2, rounding_mode="floor")
        l2 = torch.div(l1 + 1, 2, rounding_mode="floor")
        return l2


class CausalConformerBlock(nn.Module):
    """ONNX-opset-17-clean causal Conformer/Zipformer-style block."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=0, groups=d_model
        )
        self.kernel_size = kernel_size
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def _causal_attn(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = float(self.head_dim) ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        causal_mask = torch.triu(
            torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e4)
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(weights, v).transpose(1, 2).reshape(b, t, d)
        return self.out_proj(out)

    def _causal_conv(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.pw1(x.transpose(1, 2))
        a, b = torch.chunk(h, 2, dim=1)
        h = a * torch.sigmoid(b)
        # Left-only causal padding so output never peeks into future frames
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = F.silu(self.dw(h))
        h = self.conv_drop(self.pw2(h))
        return h.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        x = x + self._causal_attn(self.attn_norm(x))
        x = x + self._causal_conv(self.conv_norm(x))
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)


class WarshCTCEncoder(nn.Module):
    """
    Streaming CTC acoustic encoder matching @tilawa/core ONNX contract:
      forward(audio_features: [B, T, 80]) -> log_probs: [B, T', 48]
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.subsampling = CausalConvSubsampling4x(config.input_dim, config.d_model)
        self.blocks = nn.ModuleList(
            [
                CausalConformerBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    ffn_dim=config.ffn_dim,
                    kernel_size=config.conv_kernel_size,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.ctc_head = nn.Linear(config.d_model, config.vocab_size)

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        h = self.subsampling(audio_features)
        for blk in self.blocks:
            h = blk(h)
        logits = self.ctc_head(h)
        return F.log_softmax(logits, dim=-1)

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return self.subsampling.output_lengths(input_lengths)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def init_from_hafs_45_head(self, hafs_state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int]:
        """
        Warm-start encoder + classes 0..44 from a 45-class Hafs checkpoint while keeping
        Warsh-specific classes 45..47 (ɛ, ē, ʔ) freshly initialized.
        """
        own = self.state_dict()
        loaded = 0
        partial = 0
        for key, tensor in hafs_state_dict.items():
            if key not in own:
                continue
            if own[key].shape == tensor.shape:
                own[key].copy_(tensor)
                loaded += 1
            elif key in ("ctc_head.weight", "ctc_head.bias") and tensor.shape[0] == 45 and own[key].shape[0] == 48:
                own[key][:45].copy_(tensor)
                partial += 1
        return loaded, partial
