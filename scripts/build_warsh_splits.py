#!/usr/bin/env python3
"""Build speaker-disjoint Warsh train/val/test manifests and log Kufi vs Madani-II alignment."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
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


def main() -> None:
    rows = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    ref = json.loads(REF.read_text(encoding="utf-8"))
    index = {(int(a["surah"]), int(a["ayah"])): a for a in ref["ayahs"]}

    OUT.mkdir(parents=True, exist_ok=True)
    handles = {s: (OUT / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "val", "test")}
    stats = {
        "mapped_records": len(rows),
        "kept": Counter(),
        "missing_wav": Counter(),
        "missing_ref": 0,
        "kufi_ne_madani": 0,
        "hours": Counter(),
        "alignment_adjustments": [],
    }

    for row in rows:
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
                        "audio": row["audio_url"],
                    }
                )
        if (surah, ayah_w) not in index:
            stats["missing_ref"] += 1
            continue
        wav = CACHE / "wav" / RECITER_SLUG[reciter] / f"{surah:03d}{ayah_k:03d}.wav"
        if not wav.exists():
            stats["missing_wav"][split] += 1
            continue
        info = sf.info(str(wav))
        dur = float(info.frames) / float(info.samplerate or 16000)
        item = dict(row)
        item["split"] = split
        item["wav_path"] = str(wav.relative_to(REPO_ROOT))
        item["duration_s"] = round(dur, 3)
        item["phonemes"] = index[(surah, ayah_w)]["phonemes"]
        handles[split].write(json.dumps(item, ensure_ascii=False) + "\n")
        stats["kept"][split] += 1
        stats["hours"][split] += dur / 3600.0

    for h in handles.values():
        h.close()

    summary = {
        "numbering": "EveryAyah Warsh files are Kufi-indexed; mapped to Madani-II via everyayah_warsh_mapped_manifest.jsonl",
        "splits": {
            "train": "(Warsh) Ibrahim Al-Dosary",
            "val": "(Warsh) Yassin Al-Jazaery",
            "test": "(Warsh) Abdul Basit",
        },
        "kept": dict(stats["kept"]),
        "missing_wav": dict(stats["missing_wav"]),
        "missing_ref": stats["missing_ref"],
        "kufi_ne_madani_mapped_records": stats["kufi_ne_madani"],
        "hours": {k: round(v, 3) for k, v in stats["hours"].items()},
        "alignment_adjustments_sample": stats["alignment_adjustments"],
        "speaker_disjoint": True,
    }
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
