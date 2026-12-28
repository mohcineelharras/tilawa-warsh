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

# EveryAyah Ibrahim Al-Dosary and Yassin Al-Jazaery Warsh folders are Kufi-indexed.
# EveryAyah Abdul Basit Warsh is Madani-II indexed, except two Kufi boundary splits:
#   Ash-Shu'ara 26:210 is split across files 026210+026211 (Kufi 26:210 ends at الشياطين)
#   Al-Mulk 67:9+67:10 are merged in file 067009 (Kufi 67:9)
RECITER_NUMBERING = {
    "(Warsh) Ibrahim Al-Dosary": "kufi",
    "(Warsh) Yassin Al-Jazaery": "kufi",
    "(Warsh) Abdul Basit": "madani",
}


def abdulbasit_file_ayah(surah: int, ayah_warsh: int) -> int | None:
    """Return the EveryAyah Abdul Basit file ayah for a Madani-II Warsh ayah, or None if not 1:1."""
    surah = int(surah)
    ayah_warsh = int(ayah_warsh)
    if surah == 26:
        if ayah_warsh <= 209:
            return ayah_warsh
        if ayah_warsh == 210:
            return None
        return ayah_warsh + 1
    if surah == 67:
        if ayah_warsh <= 8:
            return ayah_warsh
        if ayah_warsh in (9, 10):
            return None
        return ayah_warsh - 1
    return ayah_warsh


def clip_stem(reciter: str, surah: int, ayah_kufi: int, ayah_warsh: int) -> str | None:
    scheme = RECITER_NUMBERING[reciter]
    if scheme == "kufi":
        return f"{int(surah):03d}{int(ayah_kufi):03d}"
    file_ayah = abdulbasit_file_ayah(surah, ayah_warsh)
    if file_ayah is None:
        return None
    return f"{int(surah):03d}{int(file_ayah):03d}"


def clip_paths(
    cache_dir: Path,
    reciter: str,
    surah: int,
    ayah_kufi: int,
    ayah_warsh: int | None = None,
) -> Tuple[Path, Path]:
    slug = RECITER_SLUG[reciter]
    if ayah_warsh is None:
        ayah_warsh = ayah_kufi
    stem = clip_stem(reciter, surah, ayah_kufi, ayah_warsh)
    if stem is None:
        # Non-1:1 Abdul Basit boundary: point at a missing sentinel so callers skip cleanly.
        stem = f"{int(surah):03d}000"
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
