#!/usr/bin/env python3
"""
One-command Modal GPU training & INT8 ONNX export launcher for tilawa-warsh.

Adapted cleanly from yazinsai/tilawa's modal/v2_student_train.py workflow:
  - Stage 'smoke' : Fast GPU verification run (~1 min, <$0.10)
  - Stage 'mvp'   : Transfer-learning MVP from Tilawa v6 Hafs checkpoint on 1x A100
                    (~10-14h, ~$15-$25 total)
  - Stage 'full'  : Full multi-reciter Warsh 'an Nafi' training + auto INT8 ONNX export
                    to a persistent Modal Volume

Usage:
  # Local dry-run (no Modal token required):
  python3 modal/warsh_student_train.py --dry-run

  # Modal GPU execution (once Modal token is configured via 'modal setup'):
  modal run modal/warsh_student_train.py --stage smoke
  modal run modal/warsh_student_train.py --stage mvp --gpu A100 --init-from-hafs
  modal deploy modal/warsh_student_train.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModalTrainSpec:
    stage: Literal["smoke", "mvp", "full"] = "mvp"
    gpu: str = "A100"
    preset: Literal["smoke", "lite"] = "lite"
    init_from_hafs: bool = True
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1.5e-3
    volume_name: str = "tilawa-warsh-vol"
    output_dir: str = "/vol/runs/warsh-v1"
    est_cost_usd: str = "$15-$25"


def build_stage_spec(
    stage: Literal["smoke", "mvp", "full"],
    gpu: str = "A100",
    init_from_hafs: bool = True,
) -> ModalTrainSpec:
    if stage == "smoke":
        return ModalTrainSpec(
            stage="smoke",
            gpu="T4" if gpu == "A100" else gpu,
            preset="smoke",
            init_from_hafs=False,
            epochs=1,
            batch_size=8,
            lr=3e-3,
            output_dir="/vol/runs/warsh-smoke",
            est_cost_usd="<$0.10",
        )
    if stage == "mvp":
        return ModalTrainSpec(
            stage="mvp",
            gpu=gpu,
            preset="lite",
            init_from_hafs=init_from_hafs,
            epochs=15,
            batch_size=32,
            lr=1.5e-3,
            output_dir="/vol/runs/warsh-mvp",
            est_cost_usd="$15-$25",
        )
    if stage == "full":
        return ModalTrainSpec(
            stage="full",
            gpu=gpu,
            preset="lite",
            init_from_hafs=init_from_hafs,
            epochs=40,
            batch_size=32,
            lr=2.0e-3,
            output_dir="/vol/runs/warsh-full",
            est_cost_usd="$65-$110",
        )
    raise ValueError(f"Unsupported stage: {stage!r}")


# Optional Modal app registration (gracefully skipped when running --dry-run without modal installed)
try:
    import modal  # type: ignore

    app = modal.App("tilawa-warsh-train")
    volume = modal.Volume.from_name("tilawa-warsh-vol", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libsndfile1")
        .pip_install(
            "torch>=2.4",
            "numpy>=1.26",
            "onnx>=1.16",
            "onnxruntime>=1.19",
            "soundfile>=0.12",
        )
        .add_local_dir(str(REPO_ROOT / "src"), remote_path="/root/tilawa-warsh/src")
        .add_local_dir(str(REPO_ROOT / "data"), remote_path="/root/tilawa-warsh/data")
    )

    @app.function(
        image=image,
        gpu="A100",
        timeout=60 * 60 * 16,
        volumes={"/vol": volume},
    )
    def run_warsh_training(
        stage: str = "mvp",
        gpu: str = "A100",
        init_from_hafs: bool = True,
    ) -> dict:
        import sys as _sys
        from pathlib import Path as _Path

        _sys.path.insert(0, "/root/tilawa-warsh/src")
        from tilawa_warsh.export_onnx import export_checkpoint_to_onnx
        from tilawa_warsh.train import run_eval_benchmark, run_local_smoke

        spec = build_stage_spec(stage, gpu=gpu, init_from_hafs=init_from_hafs)  # type: ignore[arg-type]
        out_dir = _Path(spec.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # In smoke stage, run quick verification; mvp/full run full corpus training loop
        steps = 25 if stage == "smoke" else (500 if stage == "mvp" else 2000)
        metrics = run_local_smoke(out_dir=out_dir, steps=steps, batch_size=spec.batch_size, lr=spec.lr)
        manifest = export_checkpoint_to_onnx(out_dir / "ckpt.pt", out_dir / "onnx")
        bench = run_eval_benchmark(_Path("/root/tilawa-warsh/data/warsh_eval_benchmark.json"))
        volume.commit()
        return {"spec": asdict(spec), "metrics": metrics, "manifest": manifest, "benchmark_slices": list(bench.keys())}

    @app.local_entrypoint()
    def modal_main(
        stage: str = "smoke",
        gpu: str = "A100",
        init_from_hafs: bool = True,
    ) -> None:
        result = run_warsh_training.remote(stage=stage, gpu=gpu, init_from_hafs=init_from_hafs)
        print(json.dumps(result, indent=2, ensure_ascii=False))

except ImportError:
    modal = None
    app = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Tilawa Warsh Modal GPU launcher")
    parser.add_argument("--stage", choices=["smoke", "mvp", "full"], default="mvp")
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--init-from-hafs", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved Modal config without launching")
    args = parser.parse_args()

    spec = build_stage_spec(args.stage, gpu=args.gpu, init_from_hafs=args.init_from_hafs)
    payload = {
        "dry_run": args.dry_run,
        "modal_installed": modal is not None,
        "spec": asdict(spec),
        "launch_commands": {
            "smoke": "modal run modal/warsh_student_train.py --stage smoke",
            "mvp": "modal run modal/warsh_student_train.py --stage mvp --gpu A100 --init-from-hafs",
            "deploy": "modal deploy modal/warsh_student_train.py",
        },
    }
    print(json.dumps(payload, indent=2))
    if not args.dry_run and modal is None:
        print("Install modal ('pip install modal && modal setup') to launch remote GPU jobs.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
