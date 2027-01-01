"""Approximate M_B (bias region) masks from paired near-bias and no-bias volumes.

Method: difference = near_bias - no_bias (same filename = same subject and disease effect, bias removed).
Gaussian-smooth the difference (sigma 3 voxels), keep voxels above half the peak absolute value, and take the
largest connected component. Validated only by centroid agreement across subjects, not against SimBA's atlas
ROI, so treat these as approximate. Thresholding the raw difference fails: it gives scattered speckle.

Usage: python scripts/derive_bias_masks.py --no-dir <dir> --near-dir <dir> --out <dir>
"""

import argparse
import glob
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

SIGMA = 3.0
FRACTION_OF_PEAK = 0.5


def derive_mask(no_vol, near_vol):
    diff = ndimage.gaussian_filter(near_vol.astype(np.float32) - no_vol.astype(np.float32), sigma=SIGMA)
    peak = float(np.abs(diff).max())
    if peak == 0.0:
        return np.zeros(diff.shape, dtype=bool), 0.0
    mask = np.abs(diff) > FRACTION_OF_PEAK * peak
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask, peak
    sizes = np.bincount(labels.ravel())[1:]
    return labels == (int(np.argmax(sizes)) + 1), peak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-dir", required=True)
    p.add_argument("--near-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    no = {os.path.basename(f): f for f in glob.glob(os.path.join(a.no_dir, "**", "*.nii.gz"), recursive=True)}
    near = {os.path.basename(f): f for f in glob.glob(os.path.join(a.near_dir, "**", "*.nii.gz"), recursive=True)}
    names = sorted(set(no) & set(near))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        target = out / (name[: -len(".nii.gz")] + "_MB.npz")
        if target.exists():
            continue
        no_vol = np.asanyarray(nib.load(no[name]).dataobj)
        near_vol = np.asanyarray(nib.load(near[name]).dataobj)
        mask, peak = derive_mask(no_vol, near_vol)
        np.savez_compressed(target, mask=mask, peak=peak)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(names)}", flush=True)
    print(f"done {len(names)} pairs", flush=True)


if __name__ == "__main__":
    main()
