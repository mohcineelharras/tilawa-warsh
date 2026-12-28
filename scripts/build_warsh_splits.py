#!/usr/bin/env python3
"""Build speaker-disjoint Warsh train/val/test manifests and log Kufi vs Madani-II alignment."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilawa_warsh.audio_io import RECITER_NUMBERING, clip_paths, clip_stem  # noqa: E402

MANIFEST = REPO_ROOT / "data" / "manifests" / "everyayah_warsh_mapped_manifest.jsonl"
REF = REPO_ROOT / "data" / "ref-warsh-v1-48.json"
CACHE = REPO_ROOT / "audio_cache"
OUT = REPO_ROOT / "data" / "splits"

RECITER_SLUG = {
    "(Warsh) Ibrahim Al-Dosary": "dosary",
    "(Warsh) Yassin Al-Jazaery": "jazaery",
    "(Warsh) Abdul Basit": "abdulbasit",
}
SPLIT_OF = {
    "(Warsh) Ibrahim Al-Dosary": "train",
    "(Warsh) Yassin Al-Jazaery": "val",
    "(Warsh) Abdul Basit": "test",
}
BASE_URL = {
    "(Warsh) Ibrahim Al-Dosary": "https://everyayah.com/data/warsh/warsh_ibrahim_aldosary_128kbps/",
    "(Warsh) Yassin Al-Jazaery": "https://everyayah.com/data/warsh/warsh_yassin_al_jazaery_64kbps/",
    "(Warsh) Abdul Basit": "https://everyayah.com/data/warsh/warsh_Abdul_Basit_128kbps/",
}


def kufi_for_warsh(rows: list[dict], reciter: str) -> dict[tuple[int, int], int]:
    mapping: dict[tuple[int, int], int] = {}
    for row in rows:
        if row["reciter"] != reciter:
            continue
        key = (int(row["surah"]), int(row["ayah_warsh"]))
        # Prefer the first 1:1 Kufi id when the mapped manifest lists duplicates.
        mapping.setdefault(key, int(row["ayah_kufi"]))
    return mapping


def main() -> None:
    rows = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    ref = json.loads(REF.read_text(encoding="utf-8"))
    index = {(int(a["surah"]), int(a["ayah"])): a for a in ref["ayahs"]}
    kufi_maps = {reciter: kufi_for_warsh(rows, reciter) for reciter in SPLIT_OF}

    OUT.mkdir(parents=True, exist_ok=True)
    handles = {s: (OUT / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "val", "test")}
    stats = {
        "mapped_records": len(rows),
        "kept": Counter(),
        "missing_wav": Counter(),
        "missing_ref": 0,
        "non_1to1_audio": Counter(),
        "kufi_ne_madani": 0,
        "hours": Counter(),
        "alignment_adjustments": [],
        "abdulbasit_boundary_skips": [],
    }

    # Train/val keep the Kufi-mapped EveryAyah records. Test is rebuilt from the
    # Madani-II Warsh index because Abdul Basit EveryAyah files are Madani-numbered.
    work_rows: list[dict] = []
    for row in rows:
        if row["reciter"] != "(Warsh) Abdul Basit":
            work_rows.append(row)
    for ayah in ref["ayahs"]:
        surah = int(ayah["surah"])
        ayah_w = int(ayah["ayah"])
        ayah_k = kufi_maps["(Warsh) Abdul Basit"].get((surah, ayah_w), ayah_w)
        work_rows.append(
            {
                "reciter": "(Warsh) Abdul Basit",
                "split": "test",
                "surah": surah,
                "ayah_kufi": ayah_k,
                "ayah_warsh": ayah_w,
                "text_warsh_v10": " ".join(w.get("w", "") for w in ayah.get("words") or []),
                "granularity": "ayah",
            }
        )

    for row in work_rows:
        reciter = row["reciter"]
        split = SPLIT_OF[reciter]
        surah = int(row["surah"])
        ayah_w = int(row["ayah_warsh"])
        ayah_k = int(row["ayah_kufi"])
        if ayah_k != ayah_w:
            stats["kufi_ne_madani"] += 1
            if len(stats["alignment_adjustments"]) < 25:
                stats["alignment_adjustments"].append(
                    {
                        "surah": surah,
                        "ayah_kufi": ayah_k,
                        "ayah_warsh": ayah_w,
                        "reciter": reciter,
                    }
                )
        if (surah, ayah_w) not in index:
            stats["missing_ref"] += 1
            continue
        stem = clip_stem(reciter, surah, ayah_k, ayah_w)
        if stem is None:
            stats["non_1to1_audio"][split] += 1
            if reciter == "(Warsh) Abdul Basit":
                stats["abdulbasit_boundary_skips"].append({"surah": surah, "ayah_warsh": ayah_w})
            continue
        _, wav = clip_paths(CACHE, reciter, surah, ayah_k, ayah_warsh=ayah_w)
        if not wav.exists():
            stats["missing_wav"][split] += 1
            continue
        info = sf.info(str(wav))
        dur = float(info.frames) / float(info.samplerate or 16000)
        item = dict(row)
        item["split"] = split
        item["wav_path"] = str(wav.relative_to(REPO_ROOT))
        item["audio_stem"] = stem
        item["numbering"] = RECITER_NUMBERING[reciter]
        item["audio_url"] = BASE_URL[reciter] + f"{stem}.mp3"
        item["duration_s"] = round(dur, 3)
        item["phonemes"] = index[(surah, ayah_w)]["phonemes"]
        handles[split].write(json.dumps(item, ensure_ascii=False) + "\n")
        stats["kept"][split] += 1
        stats["hours"][split] += dur / 3600.0

    for h in handles.values():
        h.close()

    summary = {
        "numbering": {
            "dosary": "EveryAyah Kufi filenames mapped to Madani-II via everyayah_warsh_mapped_manifest.jsonl",
            "jazaery": "EveryAyah Kufi filenames mapped to Madani-II via everyayah_warsh_mapped_manifest.jsonl",
            "abdulbasit": (
                "EveryAyah Abdul Basit Warsh files are Madani-II numbered (001001 = Warsh 1:1). "
                "Exceptions verified by decode: Ash-Shu'ara 26:210 is split across 026210+026211; "
                "Al-Mulk 67:9+67:10 are merged in 067009. Those non-1:1 ayahs are excluded from the test split."
            ),
        },
        "splits": {
            "train": "(Warsh) Ibrahim Al-Dosary",
            "val": "(Warsh) Yassin Al-Jazaery",
            "test": "(Warsh) Abdul Basit",
        },
        "kept": dict(stats["kept"]),
        "missing_wav": dict(stats["missing_wav"]),
        "non_1to1_audio": dict(stats["non_1to1_audio"]),
        "missing_ref": stats["missing_ref"],
        "kufi_ne_madani_mapped_records": stats["kufi_ne_madani"],
        "hours": {k: round(v, 3) for k, v in stats["hours"].items()},
        "alignment_adjustments_sample": stats["alignment_adjustments"],
        "abdulbasit_boundary_skips": stats["abdulbasit_boundary_skips"],
        "speaker_disjoint": True,
    }
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
