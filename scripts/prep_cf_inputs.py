"""Inputs for src/xai/run_counterfactual.py, from TRAIN and VAL latents only (plan v10 R1/R4; nothing from the test set): class direction d_D, bias direction d_B,
a clean probe (fit on no_bias train) for validity, and the disease atlas block mask. Output data/xai_cf/cf_inputs.npz (a few MB). CPU, seconds to a minute.
d_D = mean(no_bias latents of class 1) - mean(class 0) over train+val; d_B = mean(near_bias - no_bias twin latent) over bias_label 1 subjects of train+val."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.xai.counterfactual import probe_fit_arrays  # noqa: E402


def main():
    L = ROOT / "data" / "latents"
    def ld(n):
        return torch.load(L / n, weights_only=False)
    nt, nv, bt, bv = ld("no_bias_train.pt"), ld("no_bias_val.pt"), ld("near_bias_train.pt"), ld("near_bias_val.pt")
    Xc = torch.cat([nt["latents"], nv["latents"]]).float()
    yc = np.concatenate([np.asarray(nt["labels"].tolist()), np.asarray(nv["labels"].tolist())]).astype(int)
    d_D = (Xc[yc == 1].mean(0) - Xc[yc == 0].mean(0)).numpy()
    deltas = []
    for b, n in ((bt, nt), (bv, nv)):
        pos = {str(f): i for i, f in enumerate(n["filenames"])}
        bl = np.asarray(b["bias_labels"].tolist()).astype(int)
        for i, f in enumerate(b["filenames"]):
            if bl[i] == 1:
                deltas.append((b["latents"][i].float() - n["latents"][pos[str(f)]].float()).numpy())
    d_B = np.mean(deltas, 0)
    probe = probe_fit_arrays(nt["latents"].float().reshape(len(nt["latents"]), -1).numpy(), np.asarray(nt["labels"].tolist()).astype(int))
    D = np.load(ROOT / "data" / "masks" / "disease_grid.npy") >= 0.25
    out = ROOT / "data" / "xai_cf"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "cf_inputs.npz", d_D=d_D.astype(np.float32), d_B=d_B.astype(np.float32), probe_mu=probe["mu"], probe_sd=probe["sd"], probe_w=probe["w"],
                        probe_b=np.float32(probe["b"]), D_mask=D, n_bias_deltas=len(deltas), n_clean=len(Xc))
    print("d_D norm", float(np.linalg.norm(d_D)), "d_B norm", float(np.linalg.norm(d_B)), "n deltas", len(deltas), "D blocks", int(D.sum()))
    open(out / "dataset-metadata.json", "w").write('{"title": "beyond-pixels-cf-inputs", "id": "OWNER/beyond-pixels-cf-inputs", "licenses": [{"name": "CC0-1.0"}]}')


if __name__ == "__main__":
    main()
