"""
Exact 80-bin 16 kHz Kaldi-compatible log-Mel filterbank extractor.

Matches Tilawa v6's browser implementation (packages/tilawa-core/src/runtime/fbank.ts)
and torchaudio.compliance.kaldi.fbank(..., num_mel_bins=80, frame_length=25.0,
frame_shift=10.0, window_type="povey", preemphasis_coefficient=0.97, dither=0.0,
energy_floor=1e-10, high_freq=-400.0, snip_edges=True).

Implemented in pure NumPy (zero torchaudio ABI dependency) so CPU, macOS, and
GPU environments produce bit-consistent features.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Union

import numpy as np


@dataclass(frozen=True)
class FbankConfig:
    sample_rate: int = 16000
    num_mel_bins: int = 80
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0
    low_freq: float = 20.0
    high_freq: float = -400.0
    preemphasis: float = 0.97
    energy_floor: float = 1e-10
    povey_exponent: float = 0.85

    @property
    def frame_length_samples(self) -> int:
        return int(round(self.sample_rate * self.frame_length_ms / 1000.0))  # 400

    @property
    def frame_shift_samples(self) -> int:
        return int(round(self.sample_rate * self.frame_shift_ms / 1000.0))  # 160

    @property
    def n_fft(self) -> int:
        n = 1
        while n < self.frame_length_samples:
            n <<= 1
        return n  # 512

    @property
    def resolved_high_freq(self) -> float:
        nyquist = self.sample_rate / 2.0
        return nyquist + self.high_freq if self.high_freq <= 0 else self.high_freq


def _hz_to_mel(freq_hz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return 1127.0 * np.log(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


@lru_cache(maxsize=8)
def _povey_window(frame_length: int, exponent: float = 0.85) -> np.ndarray:
    n = np.arange(frame_length, dtype=np.float64)
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (frame_length - 1))
    return np.power(hann, exponent).astype(np.float32)


@lru_cache(maxsize=8)
def _mel_filterbank(
    sample_rate: int,
    n_fft: int,
    num_mel_bins: int,
    low_freq: float,
    high_freq: float,
) -> np.ndarray:
    num_fft_bins = n_fft // 2
    fft_bin_width = sample_rate / float(n_fft)
    mel_low = float(_hz_to_mel(low_freq))
    mel_high = float(_hz_to_mel(high_freq))
    mel_delta = (mel_high - mel_low) / (num_mel_bins + 1)

    bins = np.arange(num_fft_bins, dtype=np.float64)
    freqs_mel = _hz_to_mel(bins * fft_bin_width)

    fb = np.zeros((num_mel_bins, num_fft_bins + 1), dtype=np.float32)
    for m in range(num_mel_bins):
        left = mel_low + m * mel_delta
        center = mel_low + (m + 1) * mel_delta
        right = mel_low + (m + 2) * mel_delta
        up = (freqs_mel - left) / (center - left)
        down = (right - freqs_mel) / (right - center)
        fb[m, :num_fft_bins] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return fb


def extract_fbank(
    waveform_16k: np.ndarray,
    config: FbankConfig = FbankConfig(),
) -> np.ndarray:
    """
    Extract [T, 80] float32 Kaldi log-mel filterbank features from a 1D 16 kHz mono waveform.
    """
    wav = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    win_len = config.frame_length_samples
    hop_len = config.frame_shift_samples
    if wav.shape[0] < win_len:
        raise ValueError(
            f"Waveform too short ({wav.shape[0]} samples); need at least {win_len} samples (25 ms @ 16 kHz)."
        )

    num_frames = 1 + (wav.shape[0] - win_len) // hop_len
    # Strided frame extraction (snip_edges=True)
    strides = (wav.strides[0] * hop_len, wav.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        wav, shape=(num_frames, win_len), strides=strides
    ).copy()

    # Per-frame DC removal
    frames -= frames.mean(axis=1, keepdims=True)

    # Pre-emphasis (0.97)
    if config.preemphasis > 0.0:
        prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        frames = frames - config.preemphasis * prev

    # Povey window
    frames *= _povey_window(win_len, config.povey_exponent)[None, :]

    # Power spectrum via 512-point rFFT
    spec = np.fft.rfft(frames, n=config.n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    # Apply 80-bin mel filterbank + log with energy floor
    fb = _mel_filterbank(
        config.sample_rate,
        config.n_fft,
        config.num_mel_bins,
        config.low_freq,
        config.resolved_high_freq,
    )
    mel_energies = np.matmul(power, fb.T)
    mel_energies = np.maximum(mel_energies, np.float32(config.energy_floor))
    return np.log(mel_energies).astype(np.float32)
