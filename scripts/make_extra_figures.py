"""Extra paper figure from SAVED artifacts only (CPU, seconds). Run: .venv/bin/python scripts/make_extra_figures.py
  x2_assoc_scatter: per-subject scatter of the signed attribution mass in the bias support against the measured reliance R, biased models against matched
                    no-bias models, at phi 0.95 and at the full split (the association of RQ2, seen subject by subject).
The brain figures (x0, x1) are drawn from the raw scans by scripts/make_brain_figures.py."""
import glob
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_all_figures as M  # noqa: E402
import xai_metrics as X  # noqa: E402
import xai_report_v10 as R10  # noqa: E402
from make_paper_figures import BLUE, GREY, RED, SKY, W, panel, save  # noqa: E402

KAG = ROOT / "outputs" / "kaggle"
FILES = {"biased_095": "*/xai2-s0/outputs/xai_diff_r095_d0_s0/diffusion_maps.npz",
         "ctrl_095": "*/xai-g1/outputs/xai_ctrl_n740_d0_s0/diffusion_maps.npz",
         "biased_full": "*/xai2-s0/outputs/xai_diff_full_s0/diffusion_maps.npz",
         "ctrl_full": "*/xai-g1/outputs/xai_ctrl_full_s0/diffusion_maps.npz"}


def first(pat):
    r = sorted(glob.glob(str(KAG / pat)))
    assert r, pat
    return r[0]


def load(key):
    d = X.Z({k: v for k, v in np.load(first(FILES[key]), allow_pickle=True).items()}) if False else None
    z = np.load(first(FILES[key]), allow_pickle=True)
    d = X.Z({k: z[k] for k in z.files})
    return d


def x2_assoc_scatter():
    cells = [("phi 0.95", "biased_095", "ctrl_095"), ("full split (phi 0.43)", "biased_full", "ctrl_full")]
    fig, ax = plt.subplots(2, 2, figsize=(W * 0.82, 5.4))
    for r, (lab, kb, kc) in enumerate(cells):
        data = []
        for key in (kb, kc):
            d = load(key)
            b = X.bundle_diffusion(d, None, None, key)
            df = X.per_subject_table(b).reset_index()
            df["E"] = df["name"].map(dict(zip(b["names"], b["E"].reshape(len(b["names"]), -1).sum(1))))
            sdv = float(np.std(d["score_paired"][d["bias"] == 1].astype(float)))
            df["Rsd"] = df["R"] / sdv
            data.append(df)
        xs = np.concatenate([df["native|signedmass_0.25"].to_numpy(float) for df in data]) * 1e4
        ys = np.concatenate([df["Rsd"].to_numpy(float) for df in data])
        xl = (xs.min() - 0.03 * np.ptp(xs), xs.max() + 0.04 * np.ptp(xs))
        yl = (ys.min() - 0.1, ys.max() + 0.1)
        for c, (df, title, col) in enumerate(zip(data, ["trained with the bias", "trained without the bias\n(matched control)"], [BLUE, GREY])):
            a = ax[r, c]
            x, y = df["native|signedmass_0.25"].to_numpy(float), df["Rsd"].to_numpy(float)
            xp = x * 1e4
            conf = df["label"].to_numpy() == 0
            a.scatter(xp[~conf], y[~conf], s=9, color=SKY if c == 0 else "#bdbdbd", alpha=0.85, label="aligned subjects", linewidths=0)
            a.scatter(xp[conf], y[conf], s=11, color=RED if c == 0 else "#7f7f7f", alpha=0.9, label="conflicting subjects", linewidths=0)
            rho = R10.partial_multi(x, y, df[["E"]].to_numpy(float))
            a.set_xlim(xl); a.set_ylim(yl)
            a.axhline(0, color="k", lw=0.5)
            a.text(0.03, 0.95, f"partial Spearman given E: {rho:+.2f}\nn = {len(df)} bias subjects", transform=a.transAxes, va="top", fontsize=7)
            if r == 0:
                a.set_title(title, fontsize=7.5, color=("#1a5f99" if c == 0 else "#555555"), fontweight="bold")
            if c == 0:
                a.set_ylabel(f"{lab.replace('phi', 'φ')}\n\nreliance R (SD of twin margins)")
            if r == 0:
                a.legend(loc="lower right", fontsize=7, framealpha=1, edgecolor="none", borderpad=0.2).set_zorder(5)
            panel(a, "abcd"[2 * r + c])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.supxlabel("signed attribution mass in the bias support (×10$^{-4}$)", fontsize=8, y=0.01)
    save(fig, "x2_assoc_scatter")


if __name__ == "__main__":
    x2_assoc_scatter()
