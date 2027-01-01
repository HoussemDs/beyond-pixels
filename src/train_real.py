"""Train the class-conditional latent diffusion model on real SimBA latents, tracked in MLflow.

Run under torchrun (both GPUs of a Kaggle T4x2 session):
  REQUIRE_GPUS=2 torchrun --standalone --nproc_per_node=2 src/train_real.py \
      --latents <scenario>_train.pt --out <outdir> --steps 20000 --scenario no_bias
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.training.train_diffusion import train_diffusion  # noqa: E402
from src.utils.tracking import Tracker  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--latents", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scenario", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=8, help="per GPU")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-every-min", type=float, default=10)
    p.add_argument("--aug", default="none", choices=["none", "light"], help="latent-space augmentation arm")
    p.add_argument("--balance", action="store_true", help="group-balanced sampling over class x bias (3 Dec amendment)")
    a = p.parse_args(argv)

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    params = {"scenario": a.scenario, "latents": Path(a.latents).name, "steps": a.steps,
              "batch_per_gpu": a.batch, "world_size": world, "seed": a.seed,
              "gpus": ";".join(gpus) or "cpu", "aug": a.aug, "balance": a.balance}
    tracker = Tracker(out / "tracking", "beyond-pixels", f"diffusion_{a.scenario}", params=params,
                      enabled=rank == 0)

    t0 = time.monotonic()
    final = train_diffusion(f"{a.scenario}", a.latents, str(out / "checkpoints"), steps=a.steps,
                            seed=a.seed, batch_size=a.batch, ckpt_every_min=a.ckpt_every_min, tracker=tracker, aug=a.aug,
                            balance_csv=str(Path(__file__).resolve().parent / "data" / "splits" / "train.csv") if a.balance else None)
    wall = time.monotonic() - t0

    if rank == 0:
        summary = {"scenario": a.scenario, "balance": a.balance, "world_size": world, "gpus": gpus, "steps": a.steps,
                   "wall_s": round(wall, 1), "final_checkpoint": str(final),
                   "samples_per_s_overall": round(a.steps * a.batch * world / wall, 2)}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        tracker.log({"perf/wall_s": wall, "perf/samples_per_s_overall": summary["samples_per_s_overall"]})
        tracker.artifact(out / "summary.json")
        # the checkpoint is NOT re-uploaded as a tracker artifact (it doubled the output and made two directories match)
        tracker.end()
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
