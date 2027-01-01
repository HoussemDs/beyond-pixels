"""Kaggle CPU kernel: generate the SimBA near-bias cell (stratified, phi about 0.97) with the SimBA generator.

CPU only, so no GPU quota is used.

Inputs:
- Kaggle dataset beyond-pixels-simba-r095-small: atlas/ (SRI24 template + LPBA40 labels), code/ (generator,
  patched to write under /kaggle/working/sbb), r095/effect_distributions/{train,val,test}_dst.csv.
- Google Drive PCA zip (SimBA release). Only three members are extracted: the global subject model (isv),
  region 102 (disease) and region 164 (bias). The isv model is cut to its first N_ISV components, which is all
  the generator samples (n_comps_isv = 10).

MODE "timing": run the train split for TIMING_S seconds, log per-volume time and size, then delete the volumes.
MODE "full":   run train, val and test to completion.
"""

import glob
import os
import pickle
import subprocess
import sys
import time
import zipfile
from pathlib import Path

MODE = "timing"
TIMING_S = 2700
SPLITS = ["train", "val", "test"]
N_ISV = 10
DRIVE_ZIP_ID = "1LQeOA1mrNZm9KbWZrj5-8ZGJpMjiAzFD"
NEEDED = ["sri24_spgr_RAI_lpba40_isv", "sri24_spgr_RAI_lpba40_164", "sri24_spgr_RAI_lpba40_102"]

WORK = Path("/kaggle/working")
SBB = WORK / "sbb"
CODE = WORK / "code"
PCA_DIR = SBB / "pca_models_velo_50"
TMP = Path("/tmp/simba_pca")
LOG = WORK / "gen_report.txt"
EXPNAME = "r095"


def report(msg):
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(msg + "\n")


def find_input():
    hits = glob.glob("/kaggle/input/**/r095/effect_distributions", recursive=True)
    if not hits:
        raise SystemExit("small inputs dataset not found under /kaggle/input")
    return Path(hits[0]).parent.parent


def setup_inputs(inp):
    SBB.mkdir(parents=True, exist_ok=True)
    (SBB / EXPNAME).mkdir(exist_ok=True)
    link = SBB / "atlas"
    if not link.exists():
        link.symlink_to(inp / "atlas")
    dst = SBB / EXPNAME / "effect_distributions"
    if not dst.exists():
        dst.symlink_to(inp / "r095" / "effect_distributions")
    if CODE.exists():
        subprocess.run(["rm", "-rf", str(CODE)], check=True)
    subprocess.run(["cp", "-r", str(inp / "code"), str(CODE)], check=True)


def fetch_pca():
    PCA_DIR.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    zip_path = TMP / "pca.zip"
    if not zip_path.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
        gdown.download(id=DRIVE_ZIP_ID, output=str(zip_path), quiet=False)
    with zipfile.ZipFile(zip_path) as z:
        members = {}
        for name in z.namelist():
            base = Path(name).name
            if base in NEEDED:
                members[base] = name
        missing = [n for n in NEEDED if n not in members]
        if missing:
            raise SystemExit(f"members missing from zip: {missing}")
        for base, name in members.items():
            out = PCA_DIR / base
            if out.exists():
                continue
            with z.open(name) as src, open(out, "wb") as dst:
                while True:
                    chunk = src.read(16 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
            report(f"extracted {base} ({out.stat().st_size / 1e6:.1f} MB)")
    zip_path.unlink()


def truncate_isv():
    path = PCA_DIR / "sri24_spgr_RAI_lpba40_isv"
    sys.path.insert(0, str(CODE))
    with open(path, "rb") as f:
        pca = pickle.load(f)
    report("isv attributes before: " + ", ".join(
        f"{k}={getattr(v, 'shape', type(v).__name__)}" for k, v in vars(pca).items()))
    pca.basis = pca.basis[:, :N_ISV]
    pca.eigenvalues = pca.eigenvalues[:N_ISV]
    report("isv attributes after: " + ", ".join(
        f"{k}={getattr(v, 'shape', type(v).__name__)}" for k, v in vars(pca).items()))
    tmp_out = path.with_suffix(".trunc")
    with open(tmp_out, "wb") as f:
        pickle.dump(pca, f)
    os.replace(tmp_out, path)
    report(f"isv truncated to {N_ISV} components, {path.stat().st_size / 1e6:.2f} MB")


def generate(split, timeout):
    out = SBB / EXPNAME / split
    cmd = [sys.executable, "-u", "generate_data.py", "--d_roi", "102", "--b_roi", "164",
           "--isv", "1", "--split", split, "--expname", EXPNAME]
    log = open(WORK / f"gen_{split}.log", "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        report(f"{split}: stopped at timeout {timeout}s")
    else:
        report(f"{split}: generator exit {proc.returncode}")
    elapsed = time.time() - t0
    files = list(out.glob("*.nii.gz")) if out.exists() else []
    total = sum(f.stat().st_size for f in files)
    if files:
        report(f"{split}: {len(files)} volumes in {elapsed:.0f}s, {elapsed / len(files):.1f} s/volume, "
               f"{total / len(files) / 1e6:.2f} MB/volume, {total / 1e9:.2f} GB total")
    return files


def main():
    report(f"MODE={MODE} started {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "SimpleITK", "antspyx"], check=True)
    inp = find_input()
    setup_inputs(inp)
    fetch_pca()
    truncate_isv()
    if MODE == "timing":
        files = generate("train", TIMING_S)
        for f in files:
            f.unlink()
        report("timing run done, volumes deleted")
    elif MODE == "full":
        for split in SPLITS:
            generate(split, timeout=None)
    else:
        raise SystemExit(f"unknown MODE {MODE}")


if __name__ == "__main__":
    main()
