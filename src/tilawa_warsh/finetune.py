"""CPU/GPU fine-tuning of Tilawa v6 Lite on real Warsh 'an Nafi' ayah audio."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .alphabet import VOCAB_SIZE, decode_phonemes
from .decode import greedy_decode_ids, phoneme_error_rate
from .real_dataset import (
    TEST_RECITER,
    TRAIN_RECITER,
    VAL_RECITER,
    RealWarshAyahDataset,
    collate_real_batch,
    load_jsonl,
)
from .transfer import DEFAULT_HAFS_CKPT, build_warsh_stream_model, init_warsh_from_hafs_v6
from .v6_stream_model import fastemit_ctc_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "manifests" / "everyayah_warsh_mapped_manifest.jsonl"


def split_records(rows: List[Dict]) -> Dict[str, List[Dict]]:
    return {
        "train": [r for r in rows if r["reciter"] == TRAIN_RECITER],
        "val": [r for r in rows if r["reciter"] == VAL_RECITER],
        "test": [r for r in rows if r["reciter"] == TEST_RECITER],
    }


def cosine_lr(step: int, total: int, warmup: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    progress = (step - warmup) / float(max(1, total - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_lr + (base_lr - min_lr) * cosine


def set_trainable(model: torch.nn.Module, mode: str) -> int:
    for p in model.parameters():
        p.requires_grad = False
    if mode == "heads":
        prefixes = ("head_", "norm_40", "norm_20")
    elif mode == "last_stacks":
        prefixes = ("head_", "norm_40", "norm_20", "encoder.encoders.4", "encoder.encoders.5")
    elif mode == "full":
        for p in model.parameters():
            p.requires_grad = True
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        raise ValueError(mode)
    n = 0
    for name, p in model.named_parameters():
        if name.startswith(prefixes):
            p.requires_grad = True
            n += p.numel()
    return n


@torch.no_grad()
def evaluate_per(model, loader, max_utts: int = 80) -> Dict:
    model.eval()
    n = 0
    per_sum = 0.0
    tok_err = 0
    tok_tot = 0
    for batch in loader:
        if batch is None:
            continue
        feats, feat_lens, targets, target_lens, metas = batch
        out = model(feats, feat_lens, chunk_size=16, left_context_frames=128)
        log_probs = out["stream_phonemes"]
        lengths = out["lengths_40ms"]
        offset = 0
        for i, meta in enumerate(metas):
            tlen = int(target_lens[i].item())
            ref_ids = targets[offset : offset + tlen].tolist()
            offset += tlen
            lp = log_probs[i, : int(lengths[i].item())].cpu().numpy()
            hyp_ids = greedy_decode_ids(lp)
            ref_ph = decode_phonemes(ref_ids)
            hyp_ph = decode_phonemes(hyp_ids)
            per_sum += phoneme_error_rate(ref_ph, hyp_ph)
            tok_err += int(round(phoneme_error_rate(ref_ph, hyp_ph) * max(1, len(ref_ph))))
            tok_tot += max(1, len(ref_ph))
            n += 1
            if n >= max_utts:
                return {
                    "utts": n,
                    "per": per_sum / max(1, n),
                    "token_error_rate": tok_err / max(1, tok_tot),
                }
    return {
        "utts": n,
        "per": per_sum / max(1, n) if n else 1.0,
        "token_error_rate": tok_err / max(1, tok_tot) if tok_tot else 1.0,
    }


def train(args: argparse.Namespace) -> Dict:
    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(Path(args.manifest))
    splits = split_records(rows)
    cache_dir = Path(args.cache)

    train_ds = RealWarshAyahDataset(
        splits["train"],
        cache_dir,
        max_duration_s=args.max_duration_s,
        spec_augment=True,
        gain_jitter=True,
        seed=args.seed,
    )
    val_ds = RealWarshAyahDataset(
        splits["val"],
        cache_dir,
        max_duration_s=args.max_duration_s,
        spec_augment=False,
        gain_jitter=False,
        seed=args.seed + 1,
    )
    if args.max_train_utts:
        train_ds.records = train_ds.records[: args.max_train_utts]
    if args.max_val_utts:
        val_ds.records = val_ds.records[: args.max_val_utts]

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_real_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_real_batch,
    )

    model = build_warsh_stream_model()
    loaded, partial = init_warsh_from_hafs_v6(model, Path(args.hafs_ckpt))
    trainable = set_trainable(model, args.trainable)
    device = torch.device("cpu")
    model.to(device)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.98),
    )

    steps_per_epoch = max(1, math.ceil(len(train_ds) / max(1, args.batch_size)))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(10, int(0.05 * total_steps))
    history: List[Dict] = []
    best_per = float("inf")
    best_path = out_dir / "best.pt"
    global_step = 0
    t0 = time.time()

    meta = {
        "train_utts": len(train_ds),
        "val_utts": len(val_ds),
        "train_skipped": train_ds.skipped,
        "val_skipped": val_ds.skipped,
        "loaded_tensors": loaded,
        "partial_ctc_tensors": partial,
        "trainable_params": trainable,
        "vocab_size": VOCAB_SIZE,
        "device": str(device),
        "args": vars(args),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"event": "start", **{k: meta[k] for k in meta if k != "args"}}, default=str), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Keep dropout active only on trainable modules; encoder still in train() is OK.
        running = 0.0
        n_batches = 0
        for batch in train_loader:
            if batch is None:
                continue
            feats, feat_lens, targets, target_lens, _metas = batch
            lr = cosine_lr(global_step, total_steps, warmup, args.lr, args.min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            out = model(feats, feat_lens, chunk_size=16, left_context_frames=128)
            loss = fastemit_ctc_loss(
                out["stream_phonemes"],
                targets,
                out["lengths_40ms"],
                target_lens,
            )
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
            opt.step()
            running += float(loss.item())
            n_batches += 1
            global_step += 1
            if global_step % args.log_every == 0:
                print(
                    json.dumps(
                        {
                            "event": "step",
                            "epoch": epoch,
                            "step": global_step,
                            "lr": lr,
                            "loss": float(loss.item()),
                            "elapsed_s": time.time() - t0,
                        }
                    ),
                    flush=True,
                )

        train_loss = running / max(1, n_batches)
        val_metrics = evaluate_per(model, val_loader, max_utts=args.eval_utts)
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_per": val_metrics["per"],
            "val_token_error_rate": val_metrics["token_error_rate"],
            "val_utts": val_metrics["utts"],
            "elapsed_s": time.time() - t0,
            "lr": lr,
        }
        history.append(rec)
        print(json.dumps({"event": "epoch", **rec}), flush=True)
        ckpt = {
            "model": model.state_dict(),
            "config": model.export_metadata(),
            "epoch": epoch,
            "global_step": global_step,
            "val_per": val_metrics["per"],
            "history": history,
        }
        torch.save(ckpt, out_dir / "latest.pt")
        if val_metrics["per"] < best_per:
            best_per = val_metrics["per"]
            torch.save(ckpt, best_path)
            print(json.dumps({"event": "best", "val_per": best_per, "epoch": epoch}), flush=True)

    summary = {
        "best_val_per": best_per,
        "history": history,
        "wall_time_s": time.time() - t0,
        "best_checkpoint": str(best_path),
        "train_utts": len(train_ds),
        "val_utts": len(val_ds),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine-tune Tilawa v6 Lite on real Warsh audio")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--cache", type=Path, default=REPO_ROOT / "audio_cache")
    p.add_argument("--hafs-ckpt", type=Path, default=DEFAULT_HAFS_CKPT)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "warsh-v1")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--max-duration-s", type=float, default=16.0)
    p.add_argument("--trainable", choices=["heads", "last_stacks", "full"], default="last_stacks")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-utts", type=int, default=60)
    p.add_argument("--max-train-utts", type=int, default=0)
    p.add_argument("--max-val-utts", type=int, default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()
    summary = train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
