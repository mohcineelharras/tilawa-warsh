"""Tilawa Warsh 'an Nafi' (Azraq) offline Quran ASR training & ONNX export package."""

from .alphabet import (
    BLANK_ID,
    TILAWA_HAFS_V6_45_TOKENS,
    TILAWA_WARSH_V1_48_TOKENS,
    VOCAB_SIZE,
    decode_phonemes,
    encode_phonemes,
    warsh_g2p,
)
from .fbank import FbankConfig, extract_fbank

__version__ = "0.1.0"
__all__ = [
    "BLANK_ID",
    "TILAWA_HAFS_V6_45_TOKENS",
    "TILAWA_WARSH_V1_48_TOKENS",
    "VOCAB_SIZE",
    "decode_phonemes",
    "encode_phonemes",
    "warsh_g2p",
    "FbankConfig",
    "extract_fbank",
]
