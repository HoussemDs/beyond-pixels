"""W1 precision audit (plan v10, R12; diffusion side): compares maps of the same subjects computed with fp16 autocast
(production setting) and fp32 forward passes, both stored as float32, on the first 48 VAL subjects (never test). Also quantifies the STORAGE effect:
the fp16-autocast maps cast to float16 (as the production files are stored) vs the same maps in float32.
Per bias subject: Spearman of the native map between settings, max abs difference relative to the map peak, top-64 Dice, and the change of the
primary metrics (AUROC, mass, signed mass at the 0.25 bias-support threshold, on brain blocks of the VAL subject where available, else all blocks).
Inputs: outputs/kaggle/*/xai-audit*|xai-g3/outputs/xai_audit_<model>_{amp,fp32}/diffusion_maps.npz. Output outputs/analysis/xai_cpu/audit/summary.md. Tests: tests/test_xai_audit_compare.py."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "audit"
Q = 0.25


def spearman(a, b):
    ra, rb = rankdata(a) - rankdata(a).mean(), rankdata(b) - rankdata(b).mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else np.nan


def dice_topk(a, b, k=64):
    ta, tb = set(np.argpartition(-a, k - 1)[:k].tolist()), set(np.argpartition(-b, k - 1)[:k].tolist())
    return len(ta & tb) / k


def metrics(m, E):
    """AUROC, mass (abs map share), signed mass of a flat map in the bias support E >= Q * max(E)."""
    mask = E >= Q * E.max()
    n1, n0 = int(mask.sum()), int((~mask).sum())
    r = rankdata(np.abs(m))
    au = float((r[mask].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    ab = np.abs(m)
    return au, float(ab[mask].sum() / ab.sum()), float(m[mask].sum())


def compare(a, b, E):
    """a, b: flat maps (G,), E flat bias energy."""
    ma, mb = metrics(a, E), metrics(b, E)
    return {"spearman": spearman(a, b), "maxabs_rel": float(np.abs(a - b).max() / (np.abs(a).max() + 1e-30)), "dice64": dice_topk(np.abs(a), np.abs(b)),
            "d_auroc": mb[0] - ma[0], "d_mass": mb[1] - ma[1], "d_signedmass_rel": (mb[2] - ma[2]) / (abs(ma[2]) + 1e-30)}


def load_native(path):
    d = np.load(path, allow_pickle=True)
    own = d["own"].astype(np.float32).mean(1)
    N = own.shape[0]
    return own.reshape(N, -1), d["bias_energy"].reshape(N, -1), d["bias"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in ("r095_d0_s0", "full_s0"):
        fa = sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai-[ag][u3]*" / "outputs" / f"xai_audit_{model}_amp" / "diffusion_maps.npz")))
        fb = sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai-[ag][u3]*" / "outputs" / f"xai_audit_{model}_fp32" / "diffusion_maps.npz")))
        if not fa or not fb:
            print("missing audit files for", model); continue
        A, E, bias = load_native(fa[0]); B, _, _ = load_native(fb[0])
        for label, X, Y in (("amp vs fp32 forward", A, B), ("float32 vs float16 storage (amp maps)", A, A.astype(np.float16).astype(np.float32))):
            res = [compare(X[i], Y[i], E[i]) for i in range(len(A)) if bias[i] == 1]
            df = pd.DataFrame(res)
            rows.append({"model": model, "comparison": label, "n_bias": len(df), **{f"{c}_median": float(df[c].median()) for c in df.columns},
                         "spearman_min": float(df.spearman.min()), "d_auroc_absmax": float(df.d_auroc.abs().max())})
    df = pd.DataFrame(rows)
    (OUT / "summary.md").write_text("# fp16 vs fp32 forward and float16 storage audit (VAL subjects, native map)\n\n```\n" + (df.round(4).to_string(index=False) if len(df) else "no audit files yet") + "\n```\n")
    print(df.round(4).to_string(index=False) if len(df) else "no audit files yet")


if __name__ == "__main__":
    main()
