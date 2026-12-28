"""Greedy CTC decode, streaming Zipformer2 inference, and ayah retrieval helpers."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .alphabet import BLANK_ID, decode_phonemes
from .v6_stream_model import STREAMING_PAD, TilawaV6Stream


def greedy_decode_ids(log_probs_tv: np.ndarray, blank: int = BLANK_ID) -> List[int]:
    ids = np.argmax(log_probs_tv, axis=-1)
    out: List[int] = []
    prev = -1
    for raw in ids:
        tid = int(raw)
        if tid != prev and tid != blank:
            out.append(tid)
        prev = tid
    return out


def edit_distance(a: Sequence, b: Sequence) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def phoneme_error_rate(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(list(ref), list(hyp)) / float(len(ref))


@torch.no_grad()
def transcribe_fbank_offline(model: TilawaV6Stream, feats: np.ndarray) -> Tuple[str, np.ndarray]:
    """Full-utterance causal forward (training graph) -> phoneme string."""
    model.eval()
    x = torch.from_numpy(np.asarray(feats, dtype=np.float32)).unsqueeze(0)
    lengths = torch.tensor([x.shape[1]], dtype=torch.long)
    out = model(x, lengths, chunk_size=16, left_context_frames=128)
    lp = out["stream_phonemes"][0, : int(out["lengths_40ms"][0].item())].cpu().numpy()
    ids = greedy_decode_ids(lp)
    return decode_phonemes(ids, collapse_ctc=False), lp


@torch.no_grad()
def transcribe_fbank_streaming(model: TilawaV6Stream, feats: np.ndarray) -> Tuple[str, np.ndarray]:
    """Streaming chunked decode matching @tilawa/core v6 windowing (c16/l128/r0)."""
    model.eval()
    model.set_streaming_eval(16, 128)
    chunk = 16
    win_10 = chunk * 2 + STREAMING_PAD  # 45
    stride_10 = chunk * 2  # 32
    x = np.asarray(feats, dtype=np.float32)
    if x.shape[0] < win_10:
        pad = np.zeros((win_10 - x.shape[0], 80), dtype=np.float32)
        x = np.concatenate([x, pad], axis=0)
    states = model.get_init_states(batch_size=1, left=128, device="cpu")
    chunks: List[np.ndarray] = []
    t = 0
    while t + win_10 <= x.shape[0]:
        window = torch.from_numpy(x[t : t + win_10]).unsqueeze(0)
        heads, states = model.streaming_step(window, states, chunk=chunk, left=128, right=0)
        chunks.append(heads["stream_phonemes"][0].cpu().numpy())
        t += stride_10
    if not chunks:
        return "", np.zeros((0, model.cfg.vocab_size), dtype=np.float32)
    lp = np.concatenate(chunks, axis=0)
    ids = greedy_decode_ids(lp)
    return decode_phonemes(ids, collapse_ctc=False), lp


def rank_ayahs(
    hyp_phonemes: str,
    references: Sequence[Dict],
    *,
    top_k: int = 5,
) -> List[Tuple[int, int, float]]:
    """Return top-k (surah, ayah, PER) matches against the Warsh reference index."""
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        Levenshtein = None

    scored: List[Tuple[float, int, int]] = []
    hyp = hyp_phonemes
    for ref in references:
        ref_ph = ref["phonemes"]
        if Levenshtein is not None:
            dist = Levenshtein.distance(hyp, ref_ph)
        else:
            dist = edit_distance(list(hyp), list(ref_ph))
        denom = max(1, len(ref_ph))
        scored.append((dist / denom, int(ref["surah"]), int(ref["ayah"])))
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    return [(s, a, per) for per, s, a in scored[:top_k]]
