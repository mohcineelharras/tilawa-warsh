#!/usr/bin/env python3
"""Download EveryAyah Warsh ayah MP3s, verify integrity, decode to 16 kHz mono WAV."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data" / "manifests" / "everyayah_warsh_mapped_manifest.jsonl"
DEFAULT_OUT = REPO_ROOT / "audio_cache"

RECITER_SLUG = {
    "(Warsh) Ibrahim Al-Dosary": "dosary",
    "(Warsh) Yassin Al-Jazaery": "jazaery",
    "(Warsh) Abdul Basit": "abdulbasit",
}


def load_manifest(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def looks_like_mp3(data: bytes) -> bool:
    if len(data) < 128:
        return False
    head = data[:64].lstrip().lower()
    if head.startswith(b"<!doctype") or head.startswith(b"<html") or head.startswith(b"{") or head.startswith(b"<?xml"):
        return False
    # EveryAyah Warsh MP3s sometimes begin with a run of NUL padding before ID3/MPEG sync.
    i = 0
    limit = min(len(data) - 2, 4096)
    while i < limit and data[i] == 0:
        i += 1
    payload = data[i:]
    if payload[:3] == b"ID3":
        return True
    return len(payload) >= 2 and payload[0] == 0xFF and (payload[1] & 0xE0) == 0xE0


def download_one(url: str, dest: Path, retries: int = 4, timeout: float = 30.0) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 128:
        data = dest.read_bytes()[:4096]
        if looks_like_mp3(data):
            return True, "cached"
    last_err = "unknown"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tilawa-warsh/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").lower()
            if "html" in ctype or "json" in ctype or "text/" in ctype:
                last_err = f"bad content-type {ctype}"
            elif not looks_like_mp3(payload):
                last_err = "payload is not mp3"
            else:
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(payload)
                tmp.replace(dest)
                return True, "downloaded"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = str(exc)
        time.sleep(min(8.0, 0.6 * (2**attempt)))
    return False, last_err


def decode_wav(mp3_path: Path, wav_path: Path) -> tuple[bool, str]:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_path.exists() and wav_path.stat().st_size > 1000:
        return True, "cached"
    tmp = wav_path.with_name(wav_path.stem + ".tmp.wav")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(mp3_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-f",
        "wav",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        if not tmp.exists() or tmp.stat().st_size < 1000:
            return False, "empty wav"
        tmp.replace(wav_path)
        return True, "decoded"
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode("utf-8", "replace")[-300:]
        if tmp.exists():
            tmp.unlink()
        return False, err or "ffmpeg failed"


def reciter_slug(name: str) -> str:
    if name not in RECITER_SLUG:
        raise KeyError(name)
    return RECITER_SLUG[name]


def clip_stem(row: dict) -> str:
    reciter = row["reciter"]
    surah = int(row["surah"])
    ayah_kufi = int(row["ayah_kufi"])
    ayah_warsh = int(row.get("ayah_warsh") or ayah_kufi)
    if reciter == "(Warsh) Abdul Basit":
        # Abdul Basit EveryAyah Warsh is Madani-II numbered, with two Kufi splits.
        if surah == 26:
            file_ayah = ayah_warsh if ayah_warsh <= 209 else (None if ayah_warsh == 210 else ayah_warsh + 1)
        elif surah == 67:
            file_ayah = ayah_warsh if ayah_warsh <= 8 else (None if ayah_warsh in (9, 10) else ayah_warsh - 1)
        else:
            file_ayah = ayah_warsh
        if file_ayah is None:
            file_ayah = ayah_warsh
        return f"{surah:03d}{int(file_ayah):03d}"
    return f"{surah:03d}{ayah_kufi:03d}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-decode", action="store_true")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    if args.limit:
        rows = rows[: args.limit]

    mp3_dir = args.out / "mp3"
    wav_dir = args.out / "wav"
    log_path = args.out / "download_log.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for row in rows:
        slug = reciter_slug(row["reciter"])
        stem = clip_stem(row)
        if row["reciter"] == "(Warsh) Abdul Basit":
            row = dict(row)
            row["audio_url"] = "https://everyayah.com/data/warsh/warsh_Abdul_Basit_128kbps/" + f"{stem}.mp3"
        jobs.append((row, mp3_dir / slug / f"{stem}.mp3", wav_dir / slug / f"{stem}.wav"))

    ok = fail = 0
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_one, row["audio_url"], mp3): (row, mp3, wav) for row, mp3, wav in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            row, mp3, wav = futs[fut]
            success, msg = fut.result()
            rec = {
                "url": row["audio_url"],
                "mp3": str(mp3),
                "ok": success,
                "msg": msg,
                "reciter": row["reciter"],
                "surah": row["surah"],
                "ayah_kufi": row["ayah_kufi"],
                "ayah_warsh": row["ayah_warsh"],
            }
            if success and not args.skip_decode:
                dok, dmsg = decode_wav(mp3, wav)
                rec["decode_ok"] = dok
                rec["decode_msg"] = dmsg
                rec["wav"] = str(wav)
                success = success and dok
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if success:
                ok += 1
            else:
                fail += 1
            if i % 250 == 0 or i == len(jobs):
                elapsed = time.time() - t0
                print(f"[{i}/{len(jobs)}] ok={ok} fail={fail} elapsed={elapsed:.1f}s", flush=True)

    summary = {"total": len(jobs), "ok": ok, "fail": fail, "out": str(args.out)}
    (args.out / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    if fail:
        sys.exit(2)


if __name__ == "__main__":
    main()
