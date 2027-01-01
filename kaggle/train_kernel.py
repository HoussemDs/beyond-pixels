"""Kaggle GPU kernel: train the class-conditional latent diffusion model on one scenario's real latents.

Uses both GPUs of a T4x2 session via torchrun. Inputs: the code dataset (src/) and a latents dataset that holds
<scenario>_train.pt (and val/test). Outputs go to /kaggle/working/outputs, including the MLflow store and checkpoints.
"""

import os as _os
if _os.environ.get("ALLOW_LEGACY") != "1":  # deprecated 14 Nov: kept for provenance of the 11 Nov pilot runs only
    raise SystemExit("DEPRECATED kernel: train_kernel.py. Use kaggle/diffusion_train_eval_kernel.py (see docs/REPRODUCE.md). Set ALLOW_LEGACY=1 to run it anyway.")


import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "outputs"
SCENARIO = "no_bias"
STEPS = 20000
SEED = int(os.environ.get("TRAIN_SEED", "0"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_one(pattern, under=None):
    """Exactly one match under /kaggle/input (deduplicated by real path), else raise. Never relies on glob order."""
    hits = sorted({os.path.realpath(h) for h in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
                   if under is None or under in h})
    if len(hits) != 1:
        raise SystemExit(f"{pattern} (under={under!r}): expected exactly 1 match, got {len(hits)}: {hits}")
    log(f"found {pattern}: {hits[0]}")
    return Path(hits[0])


def write_provenance(latents):
    import torch

    d = torch.load(latents, map_location="cpu", weights_only=False)
    names = list(d["filenames"])
    h = hashlib.md5()
    with open(latents, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    prov = {"scenario": SCENARIO, "train_seed": SEED, "steps": STEPS, "train_latents": str(latents),
            "n_train": len(names), "train_latents_md5": h.hexdigest(),
            "train_filenames_md5": hashlib.md5("\n".join(names).encode()).hexdigest(),
            "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"provenance_{SCENARIO}_seed{SEED}.json").write_text(json.dumps(prov, indent=2))
    log("provenance " + json.dumps(prov))


def main():
    code_root = find_one("train_real.py").parents[1]
    latents = find_one(f"{SCENARIO}_train.pt")
    log(f"code {code_root} latents {latents}")
    write_provenance(latents)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlflow"], check=True)
    env = dict(os.environ, REQUIRE_GPUS="2")
    cmd = ["torchrun", "--standalone", "--nproc_per_node=2", str(code_root / "src" / "train_real.py"),
           "--latents", str(latents), "--out", str(OUT / f"diffusion_{SCENARIO}_seed{SEED}"),
           "--scenario", SCENARIO, "--steps", str(STEPS), "--batch", "8", "--seed", str(SEED)]
    log("launch " + " ".join(cmd))
    rc = subprocess.run(cmd, env=env, cwd=str(WORK)).returncode
    log(f"exit {rc}")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
