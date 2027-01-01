"""XAI figures from saved maps and tables (CPU, small): (1) causal patching curves, (2) partial correlation forest.
Patching: the top-k latent blocks of the own image (ordered by an explanation) are replaced by the paired no_bias image's, and the
recovery (score(k) - score_own) / (score_paired - score_own) shows how much of the causal effect the explanation's top blocks
carry; 1 = the paired score is reached, `random` = random order baseline. Outputs docs/draft_fig/xai_patching.png and xai_partial.png.
Usage: .venv/bin/python scripts/xai_figures.py"""
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "draft_fig"
LEV = np.array([2, 4, 8, 16, 32, 64, 128])
KEEP = {"diffusion": ["native:morf_signed", "native:lerf_signed", "low:morf_signed", "high:morf_signed", "random"],
        "cnn": ["ig:morf_signed", "ig:lerf_signed", "gradcam:morf_signed", "random"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), sharey=True)
    for ri, cell in enumerate(("full", "r095_d0")):
        for ci, fam in enumerate(("diffusion", "cnn")):
            a = ax[ri, ci]
            seeds = []
            for f in sorted(glob.glob(str(ROOT / "outputs/kaggle/*/xai2-s*/outputs" / f"xai_{'diff' if fam == 'diffusion' else 'cnn'}_{cell}_s*" /
                                          ("patch.npz" if fam == "diffusion" else "cnn_maps.npz")))):
                z = np.load(f, allow_pickle=True)
                if fam == "diffusion":
                    cur, so, sp, conds = z["curves"], z["score_own32"], z["score_paired32"], [str(c) for c in z["conds"]]
                else:
                    b = z["bias"] == 1
                    cur, so, sp, conds = z["patch"][b], z["fx_own"][b], z["fx_paired"][b], [str(c) for c in z["conds"]]
                d = sp - so
                ok = np.abs(d) > 1e-6
                eff = (cur[ok] - so[ok, None, None]) / d[ok, None, None]  # (subject, cond, level)
                seeds.append({c: eff[:, k, :].mean(0) for k, c in enumerate(conds)})
            for c in KEEP[fam]:
                m = np.mean([s[c] for s in seeds], axis=0)
                a.plot(LEV, m, marker="o", ms=3, lw=1.6 if c != "random" else 1.0, ls="--" if c == "random" else "-", label=c)
            a.set_xscale("log", base=2)
            a.set_title(f"{fam}, {'full split' if cell == 'full' else 'phi 0.95'} (mean of {len(seeds)} seeds)", fontsize=9)
            if ri == 1:
                a.set_xlabel("blocks replaced by the paired no-bias image")
            if ci == 0:
                a.set_ylabel("recovery of the causal effect")
            a.axhline(0, color="#999", lw=0.5)
            a.axhline(1, color="#999", lw=0.5)
            a.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "xai_patching.png", dpi=170)
    plt.close(fig)

    df = pd.read_csv(ROOT / "outputs/analysis/xai/xai_partial.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True)
    for a, fam in zip(axs, ("diffusion", "cnn")):
        d = df[df["run"].str.startswith(fam)].reset_index(drop=True)
        d["lab"] = d["run"].str.replace(f"{fam}_", "").str.replace("diff_", "").str.replace("cnn_", "") + "  " + d["metric"].str.split("|").str[1]
        for i, r in d.iterrows():
            a.plot([r.lo, r.hi], [i, i], color="#4c6ef5", lw=1.6)
            a.plot(r.partial_rho, i, "o", color="#1c3faa", ms=4)
        a.axvline(0, color="#999", lw=0.6)
        a.set_yticks(range(len(d)))
        a.set_yticklabels(d["lab"], fontsize=6.5)
        a.set_title(f"{fam}: partial Spearman with reliance given bias size", fontsize=8.5)
        a.set_xlabel("partial rho [95% CI]")
        a.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "xai_partial.png", dpi=170)
    print("wrote", OUT / "xai_patching.png", OUT / "xai_partial.png")


if __name__ == "__main__":
    main()
