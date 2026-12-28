"""
Warsh 'an Nafi' audio manifest loader, Kufi <-> Madani-II mapper, speaker-disjoint
split validator, and PyTorch Dataset for both real audio manifests and deterministic
CPU smoke training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .alphabet import VOCAB_SIZE, encode_phonemes, warsh_g2p

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_REF_PATH = DEFAULT_DATA_DIR / "ref-warsh-v1-48.json"
DEFAULT_SOURCES_PATH = DEFAULT_DATA_DIR / "warsh_sources.json"
DEFAULT_BENCHMARK_PATH = DEFAULT_DATA_DIR / "warsh_eval_benchmark.json"
DEFAULT_EVERYAYAH_MANIFEST = DEFAULT_DATA_DIR / "manifests" / "everyayah_warsh_mapped_manifest.jsonl"

# Strict speaker-disjoint splits (zero reciter leakage across train/val/test)
SPEAKER_SPLITS: Dict[str, str] = {
    "Mahmoud Khalil Al-Hussary": "train",
    "Omar Al-Qazabri": "train",
    "Aloyoon Al-Koshi": "train",
    "Abdulbasit Abdulsamad": "train",
    "Al-Qaria Yassen": "train",
    "Ibrahim Aldosari": "train",
    "Mustapha Gharbi": "train",
    "Mohammad Saayed": "train",
    "Hicham Lharraz": "train",
    "Younes Souilass": "train",
    "Rasheed Ifrad": "train",
    "Abdelaziz sheim": "train",
    "Abdelmoujib Benkirane": "val",
    "Rachid Belalya": "test",
}


@dataclass(frozen=True)
class ManifestRecord:
    reciter: str
    split: str
    surah: int
    ayah_kufi: Optional[int]
    ayah_madani_ii: Optional[int]
    audio_url: str
    text_warsh: str = ""
    phonemes: str = ""


def load_jsonl_manifest(path: Path, limit: Optional[int] = None) -> List[Dict]:
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_kufi_to_madani2_alignment(alignment_path: Path) -> Dict[Tuple[int, int], List[int]]:
    with open(alignment_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mapping: Dict[Tuple[int, int], List[int]] = {}
    for row in data["alignments"]:
        mapping[(int(row["surah"]), int(row["ayah_kufi"]))] = [int(a) for a in row["by_system"]["madani_last"]]
    return mapping


def validate_speaker_disjoint(
    train_records: Sequence[Dict],
    val_records: Sequence[Dict],
    test_records: Sequence[Dict],
) -> Dict[str, List[str]]:
    """Verify zero speaker overlap between train, val, and test manifests."""
    def speakers(recs: Sequence[Dict]) -> set[str]:
        return {str(r.get("reciter") or r.get("speaker") or "unknown") for r in recs}

    tr, va, te = speakers(train_records), speakers(val_records), speakers(test_records)
    overlap_tr_va = sorted(tr & va)
    overlap_tr_te = sorted(tr & te)
    overlap_va_te = sorted(va & te)
    if overlap_tr_va or overlap_tr_te or overlap_va_te:
        raise ValueError(
            f"Speaker leakage detected! train&val={overlap_tr_va}, train&test={overlap_tr_te}, val&test={overlap_va_te}"
        )
    return {
        "train_speakers": sorted(tr),
        "val_speakers": sorted(va),
        "test_speakers": sorted(te),
    }


def load_warsh_reference_index(ref_path: Path = DEFAULT_REF_PATH) -> Dict:
    with open(ref_path, "r", encoding="utf-8") as f:
        return json.load(f)


class SyntheticWarshFbankDataset(Dataset):
    """
    Deterministic synthetic 80-bin fbank dataset paired with REAL Warsh 'an Nafi'
    phoneme sequences from ref-warsh-v1-48.json (or canonical fallback verses).

    Used by --local-smoke to verify end-to-end CTC loss convergence, gradient flow,
    checkpoint serialization, and INT8 ONNX export on CPU (<30s, <10 GB RAM).
    """

    def __init__(
        self,
        num_samples: int = 32,
        ref_path: Optional[Path] = DEFAULT_REF_PATH,
        seed: int = 1337,
    ) -> None:
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.samples: List[Tuple[np.ndarray, List[int]]] = []

        # Deterministic class acoustic prototype templates (each token gets a distinct 80-bin spectral signature)
        proto_rng = np.random.default_rng(42)
        self.prototypes = proto_rng.normal(0.0, 1.5, size=(VOCAB_SIZE, 80)).astype(np.float32)

        target_seqs: List[List[int]] = []
        if ref_path is not None and ref_path.exists():
            ref = load_warsh_reference_index(ref_path)
            for item in ref.get("ayahs", []):
                tids = item.get("token_ids", [])
                if 8 <= len(tids) <= 24:
                    target_seqs.append(tids)
                if len(target_seqs) >= num_samples:
                    break

        if not target_seqs:
            fallback_verses = [
                "اِ۬لْحَمْدُ لِلهِ رَبِّ اِ۬لْعَٰلَمِينَ",
                "مَلِكِ يَوْمِ اِ۬لدِّينِ",
                "وَالضُّح۪ىٰ",
                "وَالَيْلِ إِذَا سَج۪ىٰ",
            ]
            for v in fallback_verses:
                ph, _ = warsh_g2p(v)
                target_seqs.append(encode_phonemes(ph))

        # Build synthetic fbank utterances: 8 frames per phoneme (so after 4x subsampling, ~2 frames/token >= CTC min)
        for i in range(num_samples):
            tids = target_seqs[i % len(target_seqs)][:16]
            frames_list: List[np.ndarray] = []
            # Leading silence (4 frames)
            frames_list.append(self.rng.normal(-2.0, 0.2, size=(4, 80)).astype(np.float32))
            for tid in tids:
                proto = self.prototypes[tid]
                seg = proto[None, :] + self.rng.normal(0.0, 0.25, size=(8, 80)).astype(np.float32)
                frames_list.append(seg)
            # Trailing silence (4 frames)
            frames_list.append(self.rng.normal(-2.0, 0.2, size=(4, 80)).astype(np.float32))
            feats = np.concatenate(frames_list, axis=0)
            self.samples.append((feats, tids))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        feats, tids = self.samples[idx]
        return torch.from_numpy(feats), torch.tensor(tids, dtype=torch.long)


def collate_ctc_batch(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length [T, 80] fbank tensors and concatenate CTC targets."""
    feat_lens = torch.tensor([x.shape[0] for x, _ in batch], dtype=torch.long)
    max_t = int(feat_lens.max().item())
    feat_dim = batch[0][0].shape[1]

    padded = torch.zeros((len(batch), max_t, feat_dim), dtype=torch.float32)
    targets_list: List[torch.Tensor] = []
    target_lens = torch.tensor([y.shape[0] for _, y in batch], dtype=torch.long)

    for i, (x, y) in enumerate(batch):
        padded[i, : x.shape[0], :] = x
        targets_list.append(y)

    targets = torch.cat(targets_list, dim=0)
    return padded, feat_lens, targets, target_lens
