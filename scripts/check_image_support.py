"""Robustness of the explanation audit to the ground-truth space (post hoc, CPU only).
The audit's bias support E is defined on the VAE latents. Here the same saved maps are scored against a support taken
from the raw images instead: 8x8x8 block means of the squared image-twin difference, blocks >= 25% of the subject's peak,
brain blocks only. Writes outputs/analysis/xai_cpu/image_support/runs.csv.
Run: .venv/bin/python scripts/check_image_support.py"""
import gzip
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xai_metrics as X  # noqa: E402
import xai_report_v10 as R10  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "image_support"
ZIPS, CACHE = {}, {}


def vol(split, name):
    z = ZIPS.setdefault(split, zipfile.ZipFile(ROOT / "data" / "simba_jamia2024" / f"{split}_bias_test.zip"))
    return np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(z.read(f"test/{name}"))).dataobj, np.float32)


def image_energy(split, name):
    if (split, name) not in CACHE:
        big = np.zeros((176, 216, 160), np.float32)
        big[:173, :211, :155] = (vol(split, name) - vol("no", name)) ** 2
        CACHE[split, name] = big.reshape(22, 8, 27, 8, 20, 8).mean((1, 3, 5)).ravel()
    return CACHE[split, name]


def score(maps_abs, signed, mask, brain):
    a, m = maps_abs[brain], mask[brain]
    return X.auroc(a, m), float(a[m].sum() / a.sum()), float(signed[brain][m].sum())


def main():
    rows = []
    paths = sorted((ROOT / "outputs" / "kaggle").glob("*/*/outputs/*/*_maps.npz"))
    for p in paths:
        run, kernel = p.parent.name, p.parts[-4]
        if "smoke" in kernel or "audit" in run or p.name not in ("diffusion_maps.npz", "cnn_maps.npz"):
            continue
        d = np.load(p, allow_pickle=True)
        if "bias_energy" not in d.files:
            continue
        split = "far" if "far" in run or "far" in kernel else "near"
        bias = np.flatnonzero(d["bias"] == 1)
        names = [str(d["names"][k]) for k in bias]
        if p.name == "diffusion_maps.npz":
            own = d["own"].astype(np.float32)[bias].mean(1).reshape(len(bias), -1)
            methods = {"native": (np.abs(own), own)}
            R = (d["score_own"] - d["score_paired"])[bias]
        else:
            methods = {"ig": (np.abs(d["abs_own"].astype(np.float32)[bias]).reshape(len(bias), -1),
                              d["ig_own"].astype(np.float32)[bias].reshape(len(bias), -1)),
                       "gradcam": (np.abs(d["cam_own"].astype(np.float32)[bias]).reshape(len(bias), -1),
                                   d["cam_own"].astype(np.float32)[bias].reshape(len(bias), -1))}
            R = (d["fx_own"] - d["fx_paired"])[bias]
        E = d["bias_energy"].astype(np.float32)[bias].reshape(len(bias), -1)
        img = np.stack([image_energy(split, n) for n in names])
        conflicting = d["labels"][bias] == 0
        for mth, (ab, signed) in methods.items():
            for space, energy in (("latent", E), ("image", img)):
                vals, total = [], []
                for i, n in enumerate(names):
                    brain = X.BRAIN[X.BRAIN_ROW[n]]
                    en = np.where(brain, energy[i], 0.0)
                    vals.append(score(ab[i], signed[i], en >= 0.25 * en.max(), brain))
                    total.append(en.sum())
                auc, mass, smass = np.array(vals).T
                c = conflicting
                rows.append(dict(kernel=kernel, run=run, split=split, method=mth, support=space, n=len(names), auroc=auc.mean(),
                                 mass=mass.mean(), auroc_conf=auc[c].mean(), mass_conf=mass[c].mean(),
                                 assoc=R10.partial_multi(smass, R, np.array(total)[:, None])))
        print(kernel, run, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)


if __name__ == "__main__":
    main()
