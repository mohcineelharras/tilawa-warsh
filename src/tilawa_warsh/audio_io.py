"""Decode cached Warsh WAV clips and extract Kaldi-compatible 80-bin fbank features."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf

from .fbank import extract_fbank

RECITER_SLUG = {
    "(Warsh) Ibrahim Al-Dosary": "dosary",
    "(Warsh) Yassin Al-Jazaery": "jazaery",
    "(Warsh) Abdul Basit": "abdulbasit",
}


def clip_paths(cache_dir: Path, reciter: str, surah: int, ayah_kufi: int) -> Tuple[Path, Path]:
    slug = RECITER_SLUG[reciter]
    stem = f"{int(surah):03d}{int(ayah_kufi):03d}"
    return cache_dir / "mp3" / slug / f"{stem}.mp3", cache_dir / "wav" / slug / f"{stem}.wav"


def load_wav_16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"{path} sample rate {sr} != 16000")
    if wav.size < 400:
        raise ValueError(f"{path} too short ({wav.size} samples)")
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak < 1e-4:
        raise ValueError(f"{path} is near-silent")
    return wav.astype(np.float32)


def wav_to_fbank(path: Path) -> np.ndarray:
    return extract_fbank(load_wav_16k(path))
