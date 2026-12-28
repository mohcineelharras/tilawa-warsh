#!/usr/bin/env python3
"""
Warsh 'an Nafi' audio corpus inspection, URL verification, and download CLI.

Supports:
  --dry-run      : Print verified corpus stats & speaker-disjoint split summary (no network)
  --verify-urls  : Send HTTP HEAD requests to sample URLs across manifests
  --limit N      : Cap number of files to inspect or download
  --out DIR      : Download target directory (when not in --dry-run)
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilawa_warsh.dataset import (
    DEFAULT_DATA_DIR,
    DEFAULT_EVERYAYAH_MANIFEST,
    DEFAULT_SOURCES_PATH,
    load_jsonl_manifest,
    validate_speaker_disjoint,
)


def head_check(url: str, timeout: float = 10.0) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "tilawa-warsh/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Warsh 'an Nafi' audio manifests & corpus")
    parser.add_argument("--dry-run", action="store_true", help="Inspect manifests without downloading")
    parser.add_argument("--verify-urls", action="store_true", help="HTTP HEAD check sample URLs")
    parser.add_argument("--limit", type=int, default=10, help="Max records to check/download")
    parser.add_argument("--out", type=Path, default=Path("/tmp/warsh-audio"), help="Download directory")
    args = parser.parse_args()

    manifests_dir = DEFAULT_DATA_DIR / "manifests"
    tr = load_jsonl_manifest(manifests_dir / "mp3quran_warsh_train.jsonl")
    va = load_jsonl_manifest(manifests_dir / "mp3quran_warsh_val.jsonl")
    te = load_jsonl_manifest(manifests_dir / "mp3quran_warsh_test.jsonl")
    ea = load_jsonl_manifest(DEFAULT_EVERYAYAH_MANIFEST)

    splits = validate_speaker_disjoint(tr, va, te)
    with open(DEFAULT_SOURCES_PATH, "r", encoding="utf-8") as f:
        sources = json.load(f)

    summary = {
        "sources_catalog_keys": list(sources.keys()),
        "everyayah_mapped_records": len(ea),
        "mp3quran_train_records": len(tr),
        "mp3quran_val_records": len(va),
        "mp3quran_test_records": len(te),
        "speaker_disjoint_verified": True,
        "speakers": splits,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.verify_urls:
        sample = ea[: args.limit]
        ok = 0
        for row in sample:
            url = row.get("audio_url") or row.get("url")
            status = head_check(url)
            if 200 <= status < 400:
                ok += 1
        print(f"Verified {ok}/{len(sample)} EveryAyah sample URLs via HTTP HEAD.")

    if not args.dry_run and not args.verify_urls:
        args.out.mkdir(parents=True, exist_ok=True)
        downloaded = 0
        for row in ea[: args.limit]:
            url = row.get("audio_url") or row.get("url")
            reciter = str(row.get("reciter", "reciter")).replace(" ", "_")
            surah = int(row.get("surah", 0))
            ayah = int(row.get("ayah_madani_ii") or row.get("ayah_kufi") or 0)
            dest = args.out / f"{reciter}_{surah:03d}_{ayah:03d}.mp3"
            if not dest.exists():
                urllib.request.urlretrieve(url, dest)
            downloaded += 1
        print(f"Downloaded {downloaded} Warsh audio clips to {args.out}")


if __name__ == "__main__":
    main()
