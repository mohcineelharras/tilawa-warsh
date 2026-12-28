#!/usr/bin/env python3
"""
Deterministic builder & verifier for data/ref-warsh-v1-48.json.

Reads ONLY the primary-source KFGQPC Warsh v10 JSON:
  /workspace/adilla/library/quran-warsh/warshData_v10.json (6,214 Madani-II ayahs, 114 surahs)

Verifies:
  - Exact 114 surahs and 6,214 Madani-II ayahs
  - Zero empty ayahs and zero out-of-vocabulary (OOV) tokens
  - All token IDs strictly within 1..47 (index 0 reserved for CTC blank)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilawa_warsh.alphabet import (
    TILAWA_WARSH_V1_48_TOKENS,
    VOCAB_SIZE,
    encode_phonemes,
    warsh_g2p,
)

DEFAULT_SOURCE = Path("/workspace/adilla/library/quran-warsh/warshData_v10.json")
DEFAULT_OUT = REPO_ROOT / "data" / "ref-warsh-v1-48.json"


def build_reference_index(source_path: Path, out_path: Path) -> dict:
    if not source_path.exists():
        raise FileNotFoundError(f"KFGQPC Warsh v10 JSON not found at {source_path}")

    with open(source_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    surahs = set()
    ayah_entries = []
    total_tokens = 0
    total_words = 0
    phenomenon_counts: Counter[str] = Counter()
    token_freq: Counter[str] = Counter()

    for r in rows:
        surah = int(r["sura_no"])
        ayah = int(r["aya_no"])
        page = str(r["page"])
        aya_text = str(r["aya_text"])
        surahs.add(surah)

        phonemes, words = warsh_g2p(aya_text, surah=surah, ayah=ayah)
        if not phonemes:
            raise ValueError(f"Empty phoneme sequence for {surah}:{ayah} ({aya_text!r})")

        token_ids = encode_phonemes(phonemes)
        for tid in token_ids:
            if not (1 <= tid < VOCAB_SIZE):
                raise ValueError(f"Out-of-range token ID {tid} at {surah}:{ayah}")

        total_tokens += len(token_ids)
        total_words += len(words)
        token_freq.update(phonemes)

        word_list = []
        for w in words:
            phenomenon_counts.update(w.phenomena)
            word_list.append({
                "w": w.word_ar,
                "p": w.phonemes,
            })

        ayah_entries.append({
            "surah": surah,
            "ayah": ayah,
            "page": page,
            "phonemes": phonemes,
            "token_ids": token_ids,
            "words": word_list,
        })

    assert len(surahs) == 114, f"Expected 114 surahs, got {len(surahs)}"
    assert len(ayah_entries) == 6214, f"Expected 6,214 Madani-II ayahs, got {len(ayah_entries)}"

    src_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    payload = {
        "schema": "tilawa-warsh-ref/v1",
        "riwayah": "warsh-an-nafi-azraq",
        "numbering_system": "madani_last",
        "source": {
            "name": "KFGQPC Warsh v10 (warshData_v10.json)",
            "sha256": src_sha256,
        },
        "alphabet": {
            "name": "tilawa-warsh-v1-48",
            "vocab_size": VOCAB_SIZE,
            "blank_id": 0,
            "tokens": TILAWA_WARSH_V1_48_TOKENS,
        },
        "stats": {
            "surahs": len(surahs),
            "ayahs": len(ayah_entries),
            "words": total_words,
            "total_tokens": total_tokens,
            "oov_tokens": 0,
            "phenomena_counts": dict(sorted(phenomenon_counts.items())),
            "warsh_specific_token_counts": {
                "taqlil_ɛ": token_freq.get("ɛ", 0),
                "imalah_kubra_ē": token_freq.get("ē", 0),
                "tashil_ʔ": token_freq.get("ʔ", 0),
                "taghliz_lam_ɫ": token_freq.get("ɫ", 0),
                "heavy_ra_ʀ": token_freq.get("ʀ", 0),
                "light_ra_ر": token_freq.get("ر", 0),
            },
        },
        "ayahs": ayah_entries,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return payload["stats"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify data/ref-warsh-v1-48.json")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    stats = build_reference_index(args.source, args.out)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Built {args.out} ({size_mb:.2f} MB)")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
