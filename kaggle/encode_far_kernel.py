"""Variant of kaggle/encode_kernel.py (18 Nov): scenario from the SCENARIO placeholder (no scenario.txt) and the VAE weights found as autoencoder.pt in an attached dataset (beyond-pixels-gate1b-inputs). Attach beyond-pixels-code-v2 (src/data/vae_encode.py and the split csvs) and beyond-pixels-gate1b-inputs.
Kaggle GPU kernel: download SimBA zips from Borealis, encode volumes with the MONAI brain VAE, save latents.

Two processes run in one 2xT4 session (one per GPU). Each process owns a fixed list of zips and never waits on the
other, so there is no collective communication. Only latents and a manifest are written to /kaggle/working;
the raw volumes are deleted after encoding each zip to stay under the working-disk limit.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

WORK = Path("/kaggle/working")
OUT = WORK / "outputs" / "latents"
RAW = WORK / "raw"
TIMEOUT_S = 60

SCENARIO = "far_bias"  # PLACEHOLDER (set by scripts/launch_kaggle.py --set SCENARIO=...); replaces scenario.txt
GPU_SPLITS = {0: ["train"], 1: ["val", "test"]}


def find_code_root():
    hits = sorted(Path("/kaggle/input").rglob("vae_encode.py"), key=lambda p: len(p.parts))
    if not hits:
        raise SystemExit("code dataset not found under /kaggle/input (expected src/data/vae_encode.py)")
    return hits[0].parents[2]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url, dest, expected_bytes):
    if dest.exists() and dest.stat().st_size == expected_bytes:
        return
    for attempt in range(1, 8):
        try:
            start = time.time()
            urllib.request.urlretrieve(url, dest)
            got = dest.stat().st_size
            log(f"downloaded {dest.name} {got/1e9:.2f} GB in {time.time()-start:.0f}s")
            if got == expected_bytes:
                return
            log(f"size mismatch on {dest.name}: {got} vs {expected_bytes}, retrying")
        except Exception as exc:
            log(f"download attempt {attempt} failed for {dest.name}: {exc}")
            time.sleep(10)
    raise SystemExit(f"could not download {dest.name}")


def run_rank(rank):
    root = find_code_root()
    sys.path.insert(0, str(root))
    import nibabel as nib
    import pandas as pd
    from src.data.vae_encode import LATENT_SHAPE, encode_volume, load_vae  # noqa: E402

    manifest_zips = json.loads((root / "src" / "data" / "simba_files.json").read_text())
    api, zips = manifest_zips["api"], manifest_zips["zips"]
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    log(f"rank {rank} device {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}")

    wts = sorted(Path("/kaggle/input").rglob("autoencoder.pt"), key=lambda p: len(p.parts))
    if len(wts) != 1:
        raise SystemExit(f"expected exactly one autoencoder.pt under /kaggle/input, found {len(wts)}")
    vae = load_vae(wts[0], device)
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    scenario = SCENARIO
    for split in GPU_SPLITS[rank]:
        name = f"{scenario}_{split}.zip"
        zinfo = zips[name]
        zpath = RAW / name
        t0 = time.time()
        download(api + str(zinfo["id"]), zpath, zinfo["bytes"])
        table = pd.read_csv(root / "src" / "data" / "splits" / f"{split}.csv")
        names = table["filename"].tolist()
        extract_dir = RAW / f"{scenario}_{split}"
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(extract_dir)
        by_name = {p.name: p for p in extract_dir.rglob("*.nii.gz")}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise SystemExit(f"{len(missing)} CSV filenames missing from {zpath.name}, e.g. {missing[0]}")
        latents = []
        t1 = time.time()
        for i, fname in enumerate(names):
            vol = np.asanyarray(nib.load(by_name[fname]).dataobj)
            latents.append(encode_volume(vae, vol, device, amp=True))
            if (i + 1) % 100 == 0:
                rate = (i + 1) / (time.time() - t1)
                log(f"rank {rank} {scenario} {split}: {i+1}/{len(names)} at {rate:.2f} vol/s")
        out = OUT / f"{scenario}_{split}_rank{rank}.pt"
        torch.save({
            "latents": torch.from_numpy(np.stack(latents)),
            "labels": torch.tensor(table["class_label"].values, dtype=torch.long),
            "bias_labels": torch.tensor(table["bias_label"].values, dtype=torch.long),
            "filenames": names,
            "scenario": scenario,
            "split": split,
            "latent_shape": LATENT_SHAPE,
        }, out)
        log(f"wrote {out.name} ({len(names)} latents) in {time.time()-t0:.0f}s total")
        shutil.rmtree(extract_dir, ignore_errors=True)
        zpath.unlink(missing_ok=True)

    log("rank done")


def main():
    if "RANK" in os.environ:
        run_rank(int(os.environ["RANK"]))
        return 0
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel"], check=True)
    procs = []
    for rank in GPU_SPLITS:
        env = dict(os.environ, RANK=str(rank), CUDA_VISIBLE_DEVICES=str(rank))
        procs.append(subprocess.Popen([sys.executable, __file__], env=env))
    codes = [p.wait() for p in procs]
    log(f"exit codes {codes}")
    return max(codes)


if __name__ == "__main__":
    raise SystemExit(main())
