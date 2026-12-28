"""Real Warsh ayah dataset backed by cached 16 kHz WAV files and the 6,214-ayah reference index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .alphabet import encode_phonemes, warsh_g2p
import soundfile as sf

from .audio_io import clip_paths, wav_to_fbank
from .dataset import DEFAULT_REF_PATH, load_warsh_reference_index

TRAIN_RECITER = "(Warsh) Ibrahim Al-Dosary"
VAL_RECITER = "(Warsh) Yassin Al-Jazaery"
TEST_RECITER = "(Warsh) Abdul Basit"


def load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ayah_lookup(ref_path: Path = DEFAULT_REF_PATH) -> Dict[Tuple[int, int], Dict]:
    ref = load_warsh_reference_index(ref_path)
    return {(int(a["surah"]), int(a["ayah"])): a for a in ref["ayahs"]}


def clean_warsh_text(text: str) -> str:
    return "".join(ch for ch in text if not ch.isdigit() and ch not in "٠١٢٣٤٥٦٧٨٩").strip()


class RealWarshAyahDataset(Dataset):
    def __init__(
        self,
        records: Sequence[Dict],
        cache_dir: Path,
        *,
        max_duration_s: float = 20.0,
        min_duration_s: float = 0.4,
        spec_augment: bool = False,
        gain_jitter: bool = False,
        seed: int = 1337,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_duration_s = max_duration_s
        self.min_duration_s = min_duration_s
        self.spec_augment = spec_augment
        self.gain_jitter = gain_jitter
        self.rng = np.random.default_rng(seed)
        self.index = ayah_lookup()
        kept: List[Dict] = []
        skipped = {"missing": 0, "duration": 0, "g2p": 0, "align": 0}
        for row in records:
            surah = int(row["surah"])
            ayah_w = int(row["ayah_warsh"])
            ref = self.index.get((surah, ayah_w))
            if ref is None:
                skipped["align"] += 1
                continue
            _, wav = clip_paths(
                self.cache_dir,
                row["reciter"],
                surah,
                int(row["ayah_kufi"]),
                ayah_warsh=ayah_w,
            )
            if not wav.exists():
                skipped["missing"] += 1
                continue
            try:
                info = sf.info(str(wav))
                dur = float(info.frames) / float(info.samplerate or 16000)
            except Exception:
                skipped["missing"] += 1
                continue
            if dur < min_duration_s or dur > max_duration_s:
                skipped["duration"] += 1
                continue
            try:
                phonemes = ref["phonemes"]
                token_ids = list(ref["token_ids"])
                # Cross-check G2P against stored index for this ayah.
                g2p_ph, _ = warsh_g2p(clean_warsh_text(row.get("text_warsh_v10") or ""), surah=surah, ayah=ayah_w)
                if g2p_ph and g2p_ph != phonemes:
                    # Prefer the canonical index; still require encodable labels.
                    token_ids = encode_phonemes(phonemes)
            except Exception:
                skipped["g2p"] += 1
                continue
            item = dict(row)
            item["wav_path"] = str(wav)
            item["phonemes"] = phonemes
            item["token_ids"] = token_ids
            kept.append(item)
        self.records = kept
        self.skipped = skipped

    def __len__(self) -> int:
        return len(self.records)

    def _augment(self, feats: np.ndarray) -> np.ndarray:
        x = feats.copy()
        if self.gain_jitter:
            x = x + np.float32(self.rng.uniform(-0.4, 0.4))
        if self.spec_augment and x.shape[0] > 8:
            t = x.shape[0]
            for _ in range(2):
                w = int(self.rng.integers(0, max(1, t // 10)))
                if w > 0:
                    t0 = int(self.rng.integers(0, max(1, t - w)))
                    x[t0 : t0 + w, :] = 0.0
            for _ in range(2):
                w = int(self.rng.integers(0, 12))
                if w > 0:
                    f0 = int(self.rng.integers(0, max(1, 80 - w)))
                    x[:, f0 : f0 + w] = 0.0
        return x

    def __getitem__(self, idx: int) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict]]:
        row = self.records[idx]
        feats = wav_to_fbank(Path(row["wav_path"]))
        dur = feats.shape[0] * 0.01
        if dur < self.min_duration_s or dur > self.max_duration_s:
            return None
        feats = self._augment(feats)
        tids = torch.tensor(row["token_ids"], dtype=torch.long)
        meta = {
            "reciter": row["reciter"],
            "surah": int(row["surah"]),
            "ayah_warsh": int(row["ayah_warsh"]),
            "ayah_kufi": int(row["ayah_kufi"]),
            "phonemes": row["phonemes"],
            "duration_s": dur,
            "wav_path": row["wav_path"],
        }
        return torch.from_numpy(feats), tids, meta


def collate_real_batch(batch: Sequence[Optional[Tuple[torch.Tensor, torch.Tensor, Dict]]]):
    kept = [b for b in batch if b is not None]
    if not kept:
        return None
    feats, targets, metas = zip(*kept)
    feat_lens = torch.tensor([x.shape[0] for x in feats], dtype=torch.long)
    max_t = int(feat_lens.max().item())
    padded = torch.zeros((len(feats), max_t, 80), dtype=torch.float32)
    target_lens = torch.tensor([y.shape[0] for y in targets], dtype=torch.long)
    for i, x in enumerate(feats):
        padded[i, : x.shape[0]] = x
    packed = torch.cat(list(targets), dim=0)
    return padded, feat_lens, packed, target_lens, list(metas)
