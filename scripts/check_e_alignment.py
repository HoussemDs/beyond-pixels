"""How well does the latent-grid bias support E register with the image-space difference? (post hoc)
For the 68 conflicting bias subjects, correlates E (squared latent difference summed over channels) with the
8x8x8 block means of the squared raw-image difference, at zero shift and at the best single shift of up to 8 voxels.
Run: .venv/bin/python scripts/check_e_alignment.py"""
import gzip
import itertools
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
LATENTS = {"near": "data/latents/near_bias_test.pt", "far": "data/latents_far/far_bias_test.pt", "no": "data/latents/no_bias_test.pt"}
OFFSETS = list(itertools.product(range(-8, 9, 4), repeat=3))


def main():
    lat = {s: torch.load(ROOT / p, weights_only=False) for s, p in LATENTS.items()}
    idx = {s: {str(n): k for k, n in enumerate(z["filenames"])} for s, z in lat.items()}
    zips = {s: zipfile.ZipFile(ROOT / "data" / "simba_jamia2024" / f"{s}_bias_test.zip") for s in LATENTS}

    def vol(s, n):
        return np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(zips[s].read(f"test/{n}"))).dataobj, np.float32)

    saved = np.load(next((ROOT / "outputs" / "kaggle").glob("*/xai2-s0/outputs/xai_diff_full_s0/diffusion_maps.npz")), allow_pickle=True)
    names = [str(n) for n, b, y in zip(saved["names"], saved["bias"], saved["labels"]) if b == 1 and y == 0]
    for s in ("near", "far"):
        r = np.zeros((len(names), len(OFFSETS)))
        for i, n in enumerate(names):
            E = ((lat[s]["latents"][idx[s][n]].float().numpy() - lat["no"]["latents"][idx["no"][n]].float().numpy()) ** 2).sum(0)
            big = np.zeros((192, 232, 176), np.float32)
            big[8:181, 8:219, 8:163] = (vol(s, n) - vol("no", n)) ** 2
            for k, (a, b, c) in enumerate(OFFSETS):
                blocks = big[8 - a:184 - a, 8 - b:224 - b, 8 - c:168 - c].reshape(22, 8, 27, 8, 20, 8).mean((1, 3, 5))
                r[i, k] = np.corrcoef(E.ravel(), blocks.ravel())[0, 1]
        mean = r.mean(0)
        best = int(mean.argmax())
        print(f"{s}: subjects {len(names)}, r at zero shift {mean[OFFSETS.index((0, 0, 0))]:.2f}, best r {mean[best]:.2f} at shift {OFFSETS[best]} voxels")


if __name__ == "__main__":
    main()
