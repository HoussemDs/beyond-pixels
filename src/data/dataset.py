import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_FILE = "image.nii.gz"
MASK_D_FILE = "mask_D.nii.gz"
MASK_B_FILE = "mask_B.nii.gz"
PAIRED_FILE = "paired_image.nii.gz"
META_FILE = "meta.json"


def _load_nifti(path):
    # fast path: an uncompressed .npy cache next to the .nii.gz (see cache_npy), about 20x faster than gunzip
    npy = path[: -len(".nii.gz")] + ".npy" if path.endswith(".nii.gz") else None
    if npy and os.path.exists(npy):
        return np.load(npy).astype(np.float32)
    import nibabel as nib

    return np.asarray(nib.load(path).dataobj, dtype=np.float32)


def _cache_one(path):
    import nibabel as nib

    out = path[: -len(".nii.gz")] + ".npy"
    if not os.path.exists(out):
        arr = np.asarray(nib.load(path).dataobj)
        if arr.dtype.kind in "iu" or np.allclose(arr, np.round(arr)):
            if arr.min() < -32768 or arr.max() > 32767:  # an int16 cast would wrap silently
                raise ValueError(f"{path}: values outside the int16 range ({arr.min()}, {arr.max()})")
            arr = arr.astype(np.int16)
        else:
            arr = arr.astype(np.float32)
        np.save(out, arr)
    return out


def cache_npy(split_dir, workers=4):
    """Write image.npy (int16 when the volume is integer valued, else float32) beside every image.nii.gz."""
    from multiprocessing import Pool

    paths = [os.path.join(split_dir, d, IMAGE_FILE) for d in sorted(os.listdir(split_dir))
             if os.path.exists(os.path.join(split_dir, d, IMAGE_FILE))]
    with Pool(workers) as pool:
        pool.map(_cache_one, paths, chunksize=8)
    return len(paths)


def zscore_nonzero(arr):
    """Z-score a volume over its nonzero voxels (background stays exactly 0)."""
    m = arr != 0
    if not m.any():
        return arr
    v = arr[m]
    out = np.zeros_like(arr)
    out[m] = (v - v.mean()) / (v.std() + 1e-6)
    return out


def _pad_to_multiple(vol, multiple=8):
    pads = [(0, (-s) % multiple) for s in vol.shape]
    return np.pad(vol, pads, mode="constant")


class SimBADataset(Dataset):
    """Layout: {root}/{cell_id}/{split}/{subject_id}/{image,mask_D,mask_B,paired_image}.nii.gz + meta.json."""

    def __init__(self, root, cell_id, split, normalize=False, with_filename=False, classifier_only=False):
        # classifier_only: return only image, label, bias_label, subject_id (no dummy mask/paired tensors: 4x less IPC)
        self.normalize, self.with_filename, self.classifier_only = normalize, with_filename, classifier_only
        self.split_dir = os.path.join(root, cell_id, split)
        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"missing split directory: {self.split_dir}")
        self.subjects = sorted(
            d for d in os.listdir(self.split_dir) if os.path.isdir(os.path.join(self.split_dir, d))
        )
        if not self.subjects:
            raise FileNotFoundError(f"no subject directories under {self.split_dir}")

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, idx):
        sid = self.subjects[idx]
        d = os.path.join(self.split_dir, sid)
        with open(os.path.join(d, META_FILE)) as f:
            meta = json.load(f)

        def vol(name, binary=False):
            arr = _load_nifti(os.path.join(d, name))
            if binary:
                arr = (arr > 0.5).astype(np.float32)
            elif self.normalize:
                arr = zscore_nonzero(arr)
            return torch.from_numpy(_pad_to_multiple(arr))[None]

        image = vol(IMAGE_FILE)

        def optional(name, binary=False):
            # Classifier-only layouts (e.g. the Borealis zips) have no masks or paired volume.
            if os.path.exists(os.path.join(d, name)):
                return vol(name, binary=binary)
            return torch.zeros_like(image)

        extra = {"filename": meta["filename"]} if self.with_filename else {}
        if self.classifier_only:
            return {**extra, "image": image, "label": int(meta["label"]), "bias_label": int(meta["bias_label"]),
                    "subject_id": sid}
        return {
            **extra,
            "image": image,
            "mask_D": optional(MASK_D_FILE, binary=True),
            "mask_B": optional(MASK_B_FILE, binary=True),
            "paired_image": optional(PAIRED_FILE),
            "label": int(meta["label"]),
            "bias_label": int(meta["bias_label"]),
            "subject_id": sid,
        }
