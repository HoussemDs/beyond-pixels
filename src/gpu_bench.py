"""Multi-GPU diffusion training check on synthetic latents, tracked in MLflow.

Run under torchrun on Kaggle:
  REQUIRE_GPUS=2 torchrun --standalone --nproc_per_node=2 src/gpu_bench.py --out /kaggle/working/outputs/gpu_bench
Rank 0 owns the tracker and writes the summary; every rank trains its slice of the global batch.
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
from src.utils.tracking import Tracker


def _wait_for(path, timeout_s=600):
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {path}")
        time.sleep(0.5)
    time.sleep(0.5)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=256, help="synthetic volumes")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=8, help="per GPU")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    latents_path = out / "synthetic_latents.pt"

    if rank == 0:
        g = torch.Generator().manual_seed(a.seed)
        data = {"latents": torch.randn(a.n, 3, 20, 28, 20, generator=g),
                "labels": torch.randint(0, 2, (a.n,), generator=g)}
        tmp = out / "synthetic_latents.tmp"
        torch.save(data, tmp)
        os.replace(tmp, latents_path)
    else:
        _wait_for(latents_path)

    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    params = {"n_volumes": a.n, "steps": a.steps, "batch_per_gpu": a.batch, "world_size": world,
              "seed": a.seed, "gpus": ";".join(devices) or "cpu"}
    tracker = Tracker(out / "tracking", "beyond-pixels", "gpu_bench", params=params,
                      enabled=rank == 0)

    t0 = time.monotonic()
    ckpt_dir = out / "checkpoints"
    final = train_diffusion("gpu_bench", str(latents_path), str(ckpt_dir), steps=a.steps,
                            seed=a.seed, batch_size=a.batch, ckpt_every_min=10, tracker=tracker)
    wall = time.monotonic() - t0

    if rank == 0:
        summary = {"world_size": world, "gpus": devices, "steps": a.steps,
                   "wall_s": round(wall, 1), "global_batch": a.batch * world,
                   "samples_per_s_overall": round(a.steps * a.batch * world / wall, 2),
                   "final_checkpoint": str(final),
                   "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
                   if torch.cuda.is_available() else 0.0}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        tracker.log({"perf/wall_s": wall, "perf/samples_per_s_overall": summary["samples_per_s_overall"],
                     "perf/peak_gpu_mem_mb": summary["peak_gpu_mem_mb"]})
        tracker.artifact(out / "summary.json")
        if final:
            tracker.artifact(final, subdir="checkpoints")
        tracker.end()
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
