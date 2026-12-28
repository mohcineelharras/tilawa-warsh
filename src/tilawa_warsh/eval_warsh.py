"""Held-out Warsh PER, ayah retrieval, and Warsh-vs-Hafs divergence evaluation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .audio_io import wav_to_fbank
from .dataset import DEFAULT_BENCHMARK_PATH, DEFAULT_REF_PATH, load_warsh_reference_index
from .decode import (
    phoneme_error_rate,
    rank_ayahs,
    transcribe_fbank_offline,
    transcribe_fbank_streaming,
)
from .real_dataset import TEST_RECITER, VAL_RECITER, RealWarshAyahDataset, load_jsonl
from .transfer import DEFAULT_HAFS_CKPT, build_warsh_stream_model
from .v6_stream_model import StreamConfig, TilawaV6Stream

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "manifests" / "everyayah_warsh_mapped_manifest.jsonl"
DEFAULT_SPLIT_DIR = REPO_ROOT / "data" / "splits"


def load_trained_model(ckpt_path: Path) -> TilawaV6Stream:
    model = build_warsh_stream_model()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_hafs_baseline(ckpt_path: Path = DEFAULT_HAFS_CKPT) -> TilawaV6Stream:
    cfg = StreamConfig(tier="lite", vocab_size=45, inventory_id="tilawa-hafs-v6-45")
    model = TilawaV6Stream(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _sample_records(records: Sequence[Dict], max_utts: int, seed: int) -> List[Dict]:
    rows = list(records)
    if max_utts and len(rows) > max_utts:
        rng = random.Random(seed)
        rows = rng.sample(rows, max_utts)
        rows.sort(key=lambda r: (int(r["surah"]), int(r["ayah_warsh"])))
    return rows


def eval_split(
    model: TilawaV6Stream,
    records: List[Dict],
    cache_dir: Path,
    *,
    max_utts: int = 0,
    max_duration_s: float = 30.0,
    retrieve: bool = True,
    references: Optional[List[Dict]] = None,
    streaming: bool = False,
    seed: int = 1337,
) -> Dict:
    sampled = _sample_records(records, max_utts, seed)
    ds = RealWarshAyahDataset(sampled, cache_dir, max_duration_s=max_duration_s, spec_augment=False)
    refs = references if references is not None else load_warsh_reference_index()["ayahs"]
    n = 0
    per_sum = 0.0
    tok_err = 0
    tok_tot = 0
    top1 = 0
    top5 = 0
    hours = 0.0
    examples = []
    decode_fn = transcribe_fbank_streaming if streaming else transcribe_fbank_offline
    for i in range(len(ds)):
        item = ds[i]
        if item is None:
            continue
        feats, _tids, meta = item
        hyp, _lp = decode_fn(model, feats.numpy())
        ref_ph = meta["phonemes"]
        per = phoneme_error_rate(ref_ph, hyp)
        per_sum += per
        tok_err += int(round(per * max(1, len(ref_ph))))
        tok_tot += max(1, len(ref_ph))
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
        if n % 50 == 0:
            print(json.dumps({"event": "eval_progress", "utts": n, "per": per_sum / n}), flush=True)
    return {
        "utts": n,
        "hours": hours,
        "per": per_sum / max(1, n),
        "token_error_rate": tok_err / max(1, tok_tot),
        "top1_ayah_accuracy": (top1 / n) if retrieve and n else None,
        "top5_ayah_accuracy": (top5 / n) if retrieve and n else None,
        "examples": examples,
        "skipped": ds.skipped,
        "available_utts": len(ds),
        "requested_utts": len(sampled),
        "streaming": streaming,
        "max_duration_s": max_duration_s,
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
    report = {}
    slices = bench.get("benchmarks", {})
    wanted = [
        "farsh_minimal_pairs_sample_100",
        "taqlil_imalah_sample_50",
        "naql_sample_50",
        "silat_mim_al_jam_sample_50",
        "madd_badal_sample_50",
    ]
    slice_names = [s for s in wanted if s in slices] or list(slices.keys())
    ds_index = {(int(r["surah"]), int(r["ayah_warsh"])): r for r in manifest_rows if r["reciter"] == reciter}

    for name in slice_names:
        items = slices.get(name) or []
        n = 0
        per_sum = 0.0
        tracked = 0
        mark_expected = 0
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
            expected_marks = [tok for tok in ("ɛ", "ē", "ʔ") if tok in meta["phonemes"]]
            mark_hits = {tok: (tok in hyp) for tok in expected_marks}
            if expected_marks:
                mark_expected += 1
                tracked += int(all(mark_hits.values()))
            if len(details) < 8:
                details.append(
                    {
                        "surah": surah,
                        "ayah": ayah,
                        "per": round(per, 4),
                        "expected_marks": expected_marks,
                        "mark_hits": mark_hits,
                        "hyp": hyp[:80],
                    }
                )
            if n >= max_per_slice:
                break
        report[name] = {
            "evaluated": n,
            "per": (per_sum / n) if n else None,
            "signature_mark_recall": (tracked / mark_expected) if mark_expected else None,
            "signature_mark_ayahs": mark_expected,
            "examples": details,
        }
    report["madani2_boundary"] = eval_madani_boundaries(model, cache_dir, manifest_rows, reciter=reciter)
    return report


def eval_madani_boundaries(
    model: TilawaV6Stream,
    cache_dir: Path,
    manifest_rows: List[Dict],
    reciter: str = TEST_RECITER,
    references: Optional[List[Dict]] = None,
) -> Dict:
    bench = json.loads(DEFAULT_BENCHMARK_PATH.read_text(encoding="utf-8"))
    divergent = bench.get("benchmarks", {}).get("verse_numbering_divergent_surahs") or []
    refs = references if references is not None else load_warsh_reference_index()["ayahs"]
    ds_index = {(int(r["surah"]), int(r["ayah_warsh"])): r for r in manifest_rows if r["reciter"] == reciter}
    n = 0
    per_sum = 0.0
    top1 = 0
    details = []
    for item in divergent:
        surah = int(item["surah"])
        last = int(item["madani_last"])
        for ayah in (1, last):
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
            ranked = rank_ayahs(hyp, refs, top_k=1)
            hit = bool(ranked) and ranked[0][0] == surah and ranked[0][1] == ayah
            per_sum += per
            top1 += int(hit)
            n += 1
            if len(details) < 12:
                details.append(
                    {
                        "surah": surah,
                        "ayah": ayah,
                        "per": round(per, 4),
                        "top1": ranked[0] if ranked else None,
                        "hit": hit,
                    }
                )
    return {
        "evaluated": n,
        "per": (per_sum / n) if n else None,
        "top1_ayah_accuracy": (top1 / n) if n else None,
        "examples": details,
    }


def load_eval_rows(split_dir: Path, manifest: Path) -> Dict[str, List[Dict]]:
    val_path = split_dir / "val.jsonl"
    test_path = split_dir / "test.jsonl"
    if val_path.exists() and test_path.exists():
        return {"val": load_jsonl(val_path), "test": load_jsonl(test_path)}
    rows = load_jsonl(manifest)
    return {
        "val": [r for r in rows if r["reciter"] == VAL_RECITER],
        "test": [r for r in rows if r["reciter"] == TEST_RECITER],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=REPO_ROOT / "audio_cache")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--splits", type=Path, default=DEFAULT_SPLIT_DIR)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "warsh-v1" / "eval.json")
    p.add_argument("--max-val", type=int, default=400)
    p.add_argument("--max-test", type=int, default=400)
    p.add_argument("--stream-utts", type=int, default=60)
    p.add_argument("--hafs-ckpt", type=Path, default=DEFAULT_HAFS_CKPT)
    p.add_argument("--no-retrieve", action="store_true")
    p.add_argument("--no-hafs", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    model = load_trained_model(args.ckpt)
    splits = load_eval_rows(args.splits, args.manifest)
    refs = load_warsh_reference_index(DEFAULT_REF_PATH)["ayahs"]
    result = {
        "val": eval_split(
            model,
            splits["val"],
            args.cache,
            max_utts=args.max_val,
            retrieve=not args.no_retrieve,
            references=refs,
            seed=args.seed,
        ),
        "test": eval_split(
            model,
            splits["test"],
            args.cache,
            max_utts=args.max_test,
            retrieve=not args.no_retrieve,
            references=refs,
            seed=args.seed + 1,
        ),
        "val_streaming": eval_split(
            model,
            splits["val"],
            args.cache,
            max_utts=args.stream_utts,
            retrieve=not args.no_retrieve,
            references=refs,
            streaming=True,
            seed=args.seed + 2,
        ),
        "test_streaming": eval_split(
            model,
            splits["test"],
            args.cache,
            max_utts=args.stream_utts,
            retrieve=not args.no_retrieve,
            references=refs,
            streaming=True,
            seed=args.seed + 3,
        ),
        "divergence_test_reciter": eval_divergence(model, args.cache, splits["test"], reciter=TEST_RECITER),
    }
    if not args.no_hafs and args.hafs_ckpt.exists():
        hafs = load_hafs_baseline(args.hafs_ckpt)
        result["hafs_baseline_test"] = eval_split(
            hafs,
            splits["test"],
            args.cache,
            max_utts=min(args.max_test, 200),
            retrieve=not args.no_retrieve,
            references=refs,
            seed=args.seed + 1,
        )
        result["hafs_baseline_divergence"] = eval_divergence(
            hafs, args.cache, splits["test"], reciter=TEST_RECITER, max_per_slice=20
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    compact = {}
    for key, value in result.items():
        if isinstance(value, dict) and "per" in value:
            compact[key] = {kk: vv for kk, vv in value.items() if kk != "examples"}
        elif isinstance(value, dict):
            compact[key] = {
                sk: ({kk: vv for kk, vv in sv.items() if kk != "examples"} if isinstance(sv, dict) else sv)
                for sk, sv in value.items()
            }
        else:
            compact[key] = value
    print(json.dumps(compact, indent=2, default=str))


if __name__ == "__main__":
    main()
