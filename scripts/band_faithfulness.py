"""W4 (plan v10): per noise band faithfulness of the diffusion maps, from saved maps and per-pair errors. CPU, seconds.
The 64 noise pairs are sorted by t and split into 8 equal-count bands (the same split as src/xai/diffusion_maps.py); the 4 DECLARED bands are the merges of
bands (0,1), (2,3), (4,5), (6,7) (confirmatory family of 4 per run); the 8-band results are exploratory. For every band b and bias subject:
  sm_b = signed attribution mass of the band map inside the bias support E (>= 0.25 of its peak), brain blocks only;
  R_b = mean over the band's pairs of [margin(own) - margin(twin)] (the reliance carried by that noise band), margin = e_class0 - e_class1.
Reported per run: (a) partial Spearman of sm_b with the band's OWN reliance R_b given E (band-matched faithfulness), with subject bootstrap 95 percent interval (1000 draws),
(b) the same within conflicting and aligned subjects, (c) mean R_b and the band gap (aligned minus conflicting accuracy from the band's own margin) = where in noise the shortcut lives.
2 seeds: estimates, not tests; seeds shown side by side. Outputs outputs/analysis/xai_cpu/bands/{bands.csv,summary.md} and docs/draft_fig/v10/f10_bands.png. Tests: tests/test_band_faithfulness.py."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "bands"
FIG = ROOT / "docs" / "draft_fig" / "v10"
Q = 0.25


def band_groups(t, nb=8):
    return np.array_split(np.argsort(t), nb)


def merge4(groups):
    return [np.concatenate([groups[2 * i], groups[2 * i + 1]]) for i in range(len(groups) // 2)]


def rank_resid(a, z):
    ra, rz = rankdata(a), rankdata(z)
    A = np.c_[np.ones_like(rz), rz]
    return ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]


def partial_rho(x, y, z):
    a, b = rank_resid(x, z), rank_resid(y, z)
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def boot_partial(x, y, z, B, rng):
    n = len(x)
    est = partial_rho(x, y, z)
    bs = [partial_rho(x[i], y[i], z[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def band_margin(err, idx):
    return (err[:, idx, 0] - err[:, idx, 1]).mean(1)


def analyse(path, brain_all, brain_row, B=1000, seed=0):
    d = np.load(path, allow_pickle=True)
    own = d["own"].astype(np.float32)  # (N, 8, D, H, W)
    N = own.shape[0]
    t, lab, bias = d["t"], d["labels"], d["bias"]
    eo, ep = d["err_own"].astype(np.float64), d["err_paired"].astype(np.float64)
    names = [str(n) for n in d["names"]]
    bi = np.where(bias == 1)[0]
    Eflat = d["bias_energy"].reshape(N, -1)
    rng = np.random.default_rng(seed)
    rows = []
    g8 = band_groups(t, 8)
    for family, groups, map_idx in (("8band", g8, [[i] for i in range(8)]), ("4declared", merge4(g8), [[2 * i, 2 * i + 1] for i in range(4)])):
        for b, (idx, mi) in enumerate(zip(groups, map_idx)):
            sm = np.zeros(len(bi)); Rb = np.zeros(len(bi)); E_sum = np.zeros(len(bi))
            for j, i in enumerate(bi):
                br = brain_all[brain_row[names[i]]].ravel()
                m = own[i][mi].mean(0).reshape(-1)
                e = np.where(br, Eflat[i], 0.0)
                mask = e >= Q * e.max()
                sm[j] = m[mask].sum(); E_sum[j] = e.sum()
            Rb = band_margin(eo, idx)[bi] - band_margin(ep, idx)[bi]
            lab_b = lab[bi]
            allm = band_margin(eo, idx)
            correct = ((allm > 0).astype(int) == lab)
            al = lab == bias
            r = {"run": Path(path).parent.name.replace("xai_", ""), "family": family, "band": b, "t_lo": float(t[idx].min()), "t_hi": float(t[idx].max()),
                 "R_band_mean": float(Rb.mean()), "band_gap_points": 100 * float(correct[al].mean() - correct[~al].mean()), "n": len(bi)}
            for gname, sel in (("all", np.ones(len(bi), bool)), ("conflicting", lab_b == 0), ("aligned", lab_b == 1)):
                est, lo, hi = boot_partial(sm[sel], Rb[sel], E_sum[sel], B, rng)
                r[f"rho_{gname}"], r[f"rho_{gname}_lo"], r[f"rho_{gname}_hi"] = est, lo, hi
            rows.append(r)
    return rows


def main():
    import xai_metrics as X
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai2-s*" / "outputs" / "xai_diff_*" / "diffusion_maps.npz"))):
        rows += analyse(f, X._BR["brain"], X.BRAIN_ROW)
        print("done", f.split("/")[-2], flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "bands.csv", index=False)
    d4 = df[df.family == "4declared"]
    txt = ["# Per noise band faithfulness (4 declared bands confirmatory; 8 bands exploratory; 2 seeds, estimates)\n", "```",
           d4[["run", "band", "t_lo", "t_hi", "band_gap_points", "R_band_mean", "rho_all", "rho_all_lo", "rho_all_hi", "rho_conflicting", "rho_aligned"]].round(3).to_string(index=False), "```"]
    (OUT / "summary.md").write_text("\n".join(txt))
    print("\n".join(txt))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for run, g in d4.groupby("run"):
        ls = "-" if "r095" in run else "--"
        col = "#0072B2" if run.endswith("s0") else "#56B4E9"
        ax[0].plot(g.band, g.band_gap_points, ls, marker="o", ms=3, color=col, label=run)
        ax[1].plot(g.band, g.rho_conflicting, ls, marker="o", ms=3, color=col)
        ax[2].plot(g.band, g.rho_aligned, ls, marker="o", ms=3, color=col)
    for a, ttl in zip(ax, ("band gap (points): where the shortcut lives", "band-matched partial rho, conflicting subjects", "band-matched partial rho, aligned subjects")):
        a.set_title(ttl, fontsize=8); a.set_xlabel("declared noise band (0 low noise)"); a.grid(alpha=.25, lw=.5); a.spines[["top", "right"]].set_visible(False)
    ax[1].axhline(0, color="k", lw=.6); ax[2].axhline(0, color="k", lw=.6); ax[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "f10_bands.png", dpi=170)


if __name__ == "__main__":
    main()
