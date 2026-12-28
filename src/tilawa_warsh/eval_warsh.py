"""Held-out Warsh PER, ayah retrieval, and Warsh-vs-Hafs divergence evaluation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .alphabet import warsh_g2p
from .audio_io import wav_to_fbank
from .dataset import DEFAULT_BENCHMARK_PATH, DEFAULT_REF_PATH, load_warsh_reference_index
from .decode import phoneme_error_rate, rank_ayahs, transcribe_fbank_offline
from .real_dataset import TEST_RECITER, VAL_RECITER, RealWarshAyahDataset, load_jsonl
from .transfer import build_warsh_stream_model
from .v6_stream_model import TilawaV6Stream

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "manifests" / "everyayah_warsh_mapped_manifest.jsonl"


def load_trained_model(ckpt_path: Path) -> TilawaV6Stream:
    model = build_warsh_stream_model()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def eval_split(
    model: TilawaV6Stream,
    records: List[Dict],
    cache_dir: Path,
    *,
    max_utts: int = 0,
    max_duration_s: float = 20.0,
    retrieve: bool = True,
    references: Optional[List[Dict]] = None,
) -> Dict:
    ds = RealWarshAyahDataset(records, cache_dir, max_duration_s=max_duration_s, spec_augment=False)
    refs = references if references is not None else load_warsh_reference_index()["ayahs"]
    n = 0
    per_sum = 0.0
    top1 = 0
    top5 = 0
    hours = 0.0
    examples = []
    limit = max_utts or len(ds)
    for i in range(len(ds)):
        item = ds[i]
        if item is None:
            continue
        feats, _tids, meta = item
        hyp, _lp = transcribe_fbank_offline(model, feats.numpy())
        ref_ph = meta["phonemes"]
        per = phoneme_error_rate(ref_ph, hyp)
        per_sum += per
        hours += float(meta["duration_s"]) / 3600.0
        hit1 = hit5 = False
        ranked = []
        if retrieve:
            ranked = rank_ayahs(hyp, refs, top_k=5)
            hit1 = bool(ranked) and ranked[0][0] == meta["surah"] and ranked[0][1] == meta["ayah_warsh"]
            hit5 = any(s == meta["surah"] and a == meta["ayah_warsh"] for s, a, _ in ranked)
            top1 += int(hit1)
            top5 += int(hit5)
        if len(examples) < 12:
            examples.append(
                {
                    "surah": meta["surah"],
                    "ayah": meta["ayah_warsh"],
                    "per": round(per, 4),
                    "ref": ref_ph[:80],
                    "hyp": hyp[:80],
                    "top1": ranked[0] if ranked else None,
                }
            )
        n += 1
        if n >= limit:
            break
    return {
        "utts": n,
        "hours": hours,
        "per": per_sum / max(1, n),
        "top1_ayah_accuracy": (top1 / n) if retrieve and n else None,
        "top5_ayah_accuracy": (top5 / n) if retrieve and n else None,
        "examples": examples,
        "skipped": ds.skipped,
        "available_utts": len(ds),
    }


def eval_divergence(
    model: TilawaV6Stream,
    cache_dir: Path,
    manifest_rows: List[Dict],
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    reciter: str = TEST_RECITER,
    max_per_slice: int = 40,
) -> Dict:
    bench = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    by_ayah = {}
    for row in manifest_rows:
        if row["reciter"] != reciter:
            continue
        by_ayah[(int(row["surah"]), int(row["ayah_warsh"]))] = row

    report = {}
    slices = bench.get("benchmarks", {})
    wanted = [
        "farsh_minimal_pairs_sample_100",
        "taqlil_imalah_sample_50",
        "naql_sample_50",
        "silat_mim_al_jam_sample_50",
        "madd_badal_sample_50",
        "madani2_boundary_sample_50",
    ]
    # Fall back to whatever slices exist.
    slice_names = [s for s in wanted if s in slices] or list(slices.keys())
    ds_index = {(int(r["surah"]), int(r["ayah_warsh"])): r for r in manifest_rows if r["reciter"] == reciter}

    for name in slice_names:
        items = slices.get(name) or []
        n = 0
        per_sum = 0.0
        tracked = 0
        details = []
        for item in items:
            surah = int(item.get("surah") or 0)
            ayah = item.get("ayah_warsh") or item.get("ayah_madani_last") or item.get("madani_last")
            if isinstance(ayah, list):
                ayah = ayah[0] if ayah else None
            if not surah or ayah is None:
                continue
            ayah = int(ayah)
            row = ds_index.get((surah, ayah))
            if row is None:
                continue
            ds = RealWarshAyahDataset([row], cache_dir, max_duration_s=30.0)
            if not ds.records:
                continue
            sample = ds[0]
            if sample is None:
                continue
            feats, _t, meta = sample
            hyp, _ = transcribe_fbank_offline(model, feats.numpy())
            per = phoneme_error_rate(meta["phonemes"], hyp)
            per_sum += per
            n += 1
            # Track whether signature Warsh tokens appear when expected.
            expected_marks = [tok for tok in ("ɛ", "ē", "ʔ") if tok in meta["phonemes"]]
            mark_hits = {tok: (tok in hyp) for tok in expected_marks}
            if expected_marks:
                tracked += int(all(mark_hits.values()))
            if len(details) < 8:
                details.append(
                    {
                        "surah": surah,
                        "ayah": ayah,
                        "per": round(per, 4),
                        "expected_marks": expected_marks,
                        "mark_hits": mark_hits,
                    }
                )
            if n >= max_per_slice:
                break
        report[name] = {
            "evaluated": n,
            "per": (per_sum / n) if n else None,
            "signature_mark_recall": (tracked / n) if n else None,
            "examples": details,
        }
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=REPO_ROOT / "audio_cache")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "warsh-v1" / "eval.json")
    p.add_argument("--max-val", type=int, default=200)
    p.add_argument("--max-test", type=int, default=200)
    p.add_argument("--no-retrieve", action="store_true")
    args = p.parse_args()

    model = load_trained_model(args.ckpt)
    rows = load_jsonl(args.manifest)
    val_rows = [r for r in rows if r["reciter"] == VAL_RECITER]
    test_rows = [r for r in rows if r["reciter"] == TEST_RECITER]
    refs = load_warsh_reference_index(DEFAULT_REF_PATH)["ayahs"]
    result = {
        "val": eval_split(
            model, val_rows, args.cache, max_utts=args.max_val, retrieve=not args.no_retrieve, references=refs
        ),
        "test": eval_split(
            model, test_rows, args.cache, max_utts=args.max_test, retrieve=not args.no_retrieve, references=refs
        ),
        "divergence_test_reciter": eval_divergence(model, args.cache, rows, reciter=TEST_RECITER),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "examples"} if isinstance(v, dict) and "per" in v else v for k, v in result.items()}, indent=2, default=str))


if __name__ == "__main__":
    main()
