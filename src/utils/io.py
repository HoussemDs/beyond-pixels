"""Naming rule and compressed float16 storage for saved maps and arrays."""

from pathlib import Path

import numpy as np

MAP_KEY = "map"


def map_name(cell_id, family, seed, stage, ext="npz"):
    return f"{cell_id}_{family}_{seed}_{stage}.{ext}"


def save_map(array, root, cell_id, family, seed, stage):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / map_name(cell_id, family, seed, stage, ext="npz")
    data = np.asarray(array).astype(np.float16)
    np.savez_compressed(path, **{MAP_KEY: data})
    return path


def load_map(root, cell_id, family, seed, stage):
    path = Path(root) / map_name(cell_id, family, seed, stage, ext="npz")
    with np.load(path) as f:
        return f[MAP_KEY]
