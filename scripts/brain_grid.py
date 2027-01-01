"""Brain mask on the 22x27x20 latent/block grid for every test subject (one tiny local pass over the no_bias test volumes):
a block is brain if at least half of its 8x8x8 voxels of the padded 176x216x160 volume are non-zero. Used by xai_metrics.py so
localization metrics compare bias blocks with other BRAIN blocks, not with empty background. Output data/masks/brain_grid_test.npz."""
import io
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
names = [str(n) for n in torch.load(ROOT / "data" / "latents" / "no_bias_test.pt", weights_only=False)["filenames"]]
out = np.zeros((len(names), 22, 27, 20), dtype=bool)
tmp = ROOT / "data" / "tmpdisk"
tmp.mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT / "data" / "simba_jamia2024" / "no_bias_test.zip") as z:
    members = {Path(n).name: n for n in z.namelist() if n.endswith(".nii.gz")}
    for i, nm in enumerate(names):
        p = tmp / "b.nii.gz"
        p.write_bytes(z.read(members[nm]))
        v = np.asarray(nib.load(p).dataobj) > 0
        v = np.pad(v, [(0, (-s) % 8) for s in v.shape])
        v = np.pad(v, [(0, 176 - v.shape[0]), (0, 216 - v.shape[1]), (0, 160 - v.shape[2])])
        out[i] = v.reshape(22, 8, 27, 8, 20, 8).mean((1, 3, 5)) >= 0.5
        if i % 100 == 0:
            print(i, out[i].sum(), flush=True)
np.savez_compressed(ROOT / "data" / "masks" / "brain_grid_test.npz", brain=out, names=np.array(names))
print("done", out.mean())
