"""Paper figures from SAVED artifacts only (plan v10, F7). CPU, seconds. Run: .venv/bin/python scripts/make_all_figures.py
Outputs docs/draft_fig/v10/*.png. Every figure reads files under outputs/ (manifest, outputs/analysis/xai_cpu/*), nothing is recomputed from models.
Latent-space analyses see about 67 percent of the bias amplitude (Gate 1b): stated in the captions."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "outputs" / "analysis" / "xai_cpu"
OUT = ROOT / "docs" / "draft_fig" / "v10"
C = {"diffusion": "#0072B2", "cnn": "#D55E00", "ctrl": "#7f7f7f"}
CELLS = {"full": 0.43, "r0.80": 0.80, "r0.95": 0.95}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.5)


def fig_twin_shift():
    d = pd.read_csv(A / "twin" / "per_run.csv")
    d = d[d.scenario == "near_bias"]
    d = d[(d.variant.isin(["v1", "v2"])) & d.subset.isin(CELLS)]
    d = d[~((d.family == "diffusion") & (d.variant != "v1"))]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for fam in ("diffusion", "cnn"):
        s = d[d.family == fam]
        x = s.subset.map(CELLS).to_numpy() + (0.006 if fam == "cnn" else -0.006)
        ax[0].errorbar(x, s.shift_z_mean, yerr=[s.shift_z_mean - s.shift_z_lo, s.shift_z_hi - s.shift_z_mean], fmt="o", ms=4, color=C[fam], alpha=.8, label=fam, lw=.8)
        ax[1].scatter(x, s.worst_group_acc, color=C[fam], s=18, alpha=.8, label=fam)
    ax[0].set_ylabel("twin shift (SD of twin margins)"); ax[1].set_ylabel("worst-group accuracy")
    for a in ax:
        a.set_xlabel("train correlation phi"); style(a); a.set_xticks(list(CELLS.values()))
    ax[0].legend(frameon=False)
    fig.suptitle("Reliance on the bias: one dot per seed or draw (arms excluded; latent-space caveat n/a, behaviour on raw volumes for CNN)", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "f3_twin_shift.png", dpi=170); plt.close(fig)


def fig_baselines():
    s = pd.read_csv(A / "baselines" / "summary.csv")
    maps = ["model:native", "model:ig", "model:gradcam", "base:shuffled_subject", "base:z_mag", "base:local_var", "base:random_smooth"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    runs = sorted(r for r in s.run.unique() if "r095" in r)
    for k, (col, ttl) in enumerate((("auroc", "localisation AUROC (bias support)"), ("mass", "attribution mass in bias support"), ("mass_over_mirror", "mass in bias / mass in mirrored placebo"))):
        a = ax[k]
        for i, m in enumerate(maps):
            v = s[(s.run.isin(runs)) & (s["map"] == m)][col]
            if v.empty:
                continue
            fam = "diffusion" if m == "model:native" else ("cnn" if m.startswith("model:") else "ctrl")
            a.scatter(v, np.full(len(v), i), color=C[fam], s=22, alpha=.85)
        a.set_yticks(range(len(maps))); a.set_yticklabels([m.split(":")[1] + (" (model)" if m.startswith("model") else "") for m in maps] if k == 0 else [])
        a.invert_yaxis(); a.set_title(ttl, fontsize=8); style(a)
        if col == "mass_over_mirror":
            a.axvline(1, color="k", lw=.6, ls="--")
    fig.suptitle("r0.95: models vs model-free baselines and another subject's map (shuffled). Latent grid, 67 percent of the bias amplitude", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "f6_baselines.png", dpi=170); plt.close(fig)


def fig_partial():
    d = pd.read_csv(A / "report_v10" / "partial_multi.csv")
    d = d[d.metric.str.contains("signedmass")]
    covs = ["E", "E+label+S+D", "E | label=0 (conflicting)", "E | label=1 (aligned)"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for k, (cell_suffix, ttl) in enumerate((("r095_d0", "r0.95"), ("full", "full split"))):
        a = ax[k]
        for fam in ("diffusion", "cnn"):
            for sd, mk in (("0", "o"), ("1", "s")):
                s = d[(d.family == fam) & d.cell.str.endswith(cell_suffix) & (d.seed.astype(str) == sd)].set_index("covariates").reindex(covs)
                x = np.arange(len(covs)) + (0.12 if fam == "cnn" else -0.12) + (0.04 if sd == "1" else 0)
                a.errorbar(x, s.partial_rho, yerr=[s.partial_rho - s.lo, s.hi - s.partial_rho], fmt=mk, ms=4, color=C[fam], lw=.8, label=f"{fam} seed {sd}")
        a.axhline(0, color="k", lw=.6); a.set_xticks(range(len(covs))); a.set_xticklabels(["given E", "E+label\n+S+D", "conflicting\n(given E)", "aligned\n(given E)"], fontsize=8)
        a.set_title(ttl, fontsize=9); style(a)
    ax[0].set_ylabel("partial Spearman, signed mass vs causal reliance"); ax[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Explanation vs causal reliance: the pooled association depends on the subject group and the covariates (2 seeds: estimates, not tests)", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "f7_partial_groups.png", dpi=170); plt.close(fig)


def fig_reliability_and_spectrum():
    c = pd.read_csv(A / "mc" / "convergence.csv")
    sh = pd.read_csv(A / "spectral" / "shells.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for run, g in c.groupby("run"):
        ax[0].plot(g.pairs, 100 * g.gap_sd, "o-", ms=3, lw=1, label=run)
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("noise pairs used"); ax[0].set_ylabel("SD of the accuracy gap over subsets (points)"); ax[0].legend(frameon=False, fontsize=6); style(ax[0])
    for name, col in (("bias_effect", C["cnn"]), ("disease_effect", C["diffusion"]), ("control_random_halves", C["ctrl"])):
        g = sh[sh.signal == name]
        ax[1].semilogy(g.shell, g.power, "o-", color=col, ms=3, label=name)
    ax[1].axhline(1, color="k", lw=.6, ls="--"); ax[1].set_xlabel("radial frequency shell"); ax[1].set_ylabel("mean Fourier power (noise = 1 per mode)"); ax[1].legend(frameon=False, fontsize=7); style(ax[1])
    fig.suptitle("Monte-Carlo noise of the score (left) and latent spectrum of the effects (right; post-dictive heuristic, 67 percent bias amplitude)", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "f4_mc_spectrum.png", dpi=170); plt.close(fig)


def fig_stability():
    d = pd.read_csv(A / "stability" / "summary.csv")
    d = d[(d.group == "bias") & d.pair.str.contains("seed0_vs_seed1")]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    lab = [f"{p.split('|')[0]} {p.split('|')[1]}\n{m.split('~')[0]}" for p, m in zip(d.pair, d.methods)]
    ax.bar(np.arange(len(d)) - .18, d.spearman_median, .35, color=C["diffusion"], label="Spearman")
    ax.bar(np.arange(len(d)) + .18, d.dice64_median, .35, color=C["cnn"], label="top-64 Dice")
    ax.set_xticks(range(len(d))); ax.set_xticklabels(lab, fontsize=6); ax.legend(frameon=False, fontsize=7); ax.set_ylabel("seed 0 vs seed 1 (median over subjects)"); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "f8_repeatability.png", dpi=170); plt.close(fig)


def _slice_views(vol, c):
    """Three orthogonal slices of a (D, H, W) array through voxel c, oriented for display (axis names: grid axes 0, 1, 2)."""
    return [vol[c[0], :, :].T, vol[:, c[1], :].T, vol[:, :, c[2]].T]


def _mean_abs_map(path, names_brain, row, conflicting_only=True, key="abs"):
    d = np.load(path, allow_pickle=True)
    nm = [str(n) for n in d["names"]]
    sel = np.where((d["bias"] == 1) & ((d["labels"] == 0) if conflicting_only else True))[0]
    if "own" in d.files:  # diffusion: mean over bands of the signed band maps
        maps = np.abs(d["own"][sel].astype(np.float32).mean(1))
    else:  # CNN
        maps = d["abs_own"][sel].astype(np.float32)
    acc = []
    for k, i in enumerate(sel):
        m = maps[k].reshape(22, 27, 20)
        b = names_brain[row[nm[i]]]
        m = np.where(b, m, 0.0)
        acc.append(m / m.sum())
    E = d["bias_energy"][sel].reshape(len(sel), 22, 27, 20)
    return np.mean(acc, 0), E.mean(0)


def fig_brains():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import glob
    import xai_metrics as X
    brain_all, row = X._BR["brain"], X.BRAIN_ROW
    common = brain_all.mean(0) >= 0.9
    D = np.load(ROOT / "data" / "masks" / "disease_grid.npy") >= 0.25
    kag = ROOT / "outputs" / "kaggle"
    def first(pat):
        r = sorted(glob.glob(str(kag / pat)))
        return r[0] if r else None
    panels = [("diffusion r0.95 (seed 0)", first("*/xai2-s0/outputs/xai_diff_r095_d0_s0/diffusion_maps.npz")),
              ("matched no-bias control (n740)", first("*/xai-g1/outputs/xai_ctrl_n740_d0_s0/diffusion_maps.npz")),
              ("CNN IG r0.95 (seed 0)", first("*/xai2-s0/outputs/xai_cnn_r095_d0_s0/cnn_maps.npz")),
              ("CNN no-bias control (IG)", first("*/xai-g2/outputs/xai_cnn_ctrl_n740_s0/cnn_maps.npz"))]
    maps = []
    for ttl, p in panels:
        maps.append((ttl, None if p is None else _mean_abs_map(p, brain_all, row)))
    E = next(m[1] for _, m in maps if m is not None)
    Em = E >= 0.25 * E.max()
    c = [int(round(np.average(np.indices(E.shape)[a], weights=E))) for a in range(3)]
    nrow = len(maps) + 1
    fig, ax = plt.subplots(nrow, 3, figsize=(7.5, 2.0 * nrow))
    names = ["sagittal-like (axis 0)", "coronal-like (axis 1)", "axial-like (axis 2)"]
    outline = _slice_views(common.astype(float), c)
    emask = _slice_views(Em.astype(float), c)
    dmask = _slice_views(D.astype(float), c)
    for j in range(3):
        a = ax[0, j]
        a.imshow(outline[j], cmap="gray_r", vmin=0, vmax=2, origin="lower")
        a.contour(emask[j], levels=[0.5], colors="#00BFFF", linewidths=1.2)
        a.contour(dmask[j], levels=[0.5], colors="#FFA500", linewidths=1.2)
        a.set_title(names[j], fontsize=7)
    ax[0, 0].set_ylabel("bias support (blue)\ndisease atlas (orange)", fontsize=6)
    for i, (ttl, m) in enumerate(maps, start=1):
        if m is None:
            for j in range(3):
                ax[i, j].axis("off")
            ax[i, 1].text(0.5, 0.5, ttl + ": pending (kernel running)", fontsize=7, ha="center", va="center", transform=ax[i, 1].transAxes)
            continue
        vol = m[0]
        views = _slice_views(vol, c)
        vmax = np.percentile(vol[common], 99.5)
        for j in range(3):
            a = ax[i, j]
            a.imshow(outline[j], cmap="gray_r", vmin=0, vmax=3, origin="lower")
            a.imshow(np.ma.masked_where(outline[j] < 0.5, views[j]), cmap="magma", vmin=0, vmax=vmax, origin="lower", alpha=0.9)
            a.contour(emask[j], levels=[0.5], colors="#00BFFF", linewidths=1.0)
        ax[i, 0].set_ylabel(ttl, fontsize=6)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Mean attribution (|map|, brain-normalised) over the 68 conflicting bias subjects on the 22x27x20 latent grid;\nslices through the bias support centroid. Latent grid: 67% of the bias amplitude (Gate 1b).", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "f11_brains.png", dpi=190); plt.close(fig)


def fig_controls_twin():
    import glob
    rows = []
    for f in sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai-g1" / "outputs" / "xai_*" / "diffusion_maps.npz"))):
        d = np.load(f, allow_pickle=True); bi = d["bias"] == 1
        so, sp = d["score_own"][bi].astype(float), d["score_paired"][bi].astype(float)
        rows.append((Path(f).parent.name.replace("xai_", ""), float((so - sp).mean() / sp.std())))
    for f in sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai2-s*" / "outputs" / "xai_diff_*" / "diffusion_maps.npz"))):
        d = np.load(f, allow_pickle=True); bi = d["bias"] == 1
        so, sp = d["score_own"][bi].astype(float), d["score_paired"][bi].astype(float)
        rows.append((Path(f).parent.name.replace("xai_", ""), float((so - sp).mean() / sp.std())))
    rows.sort(key=lambda r: (r[0].startswith("ctrl"), r[0]))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    cols = [C["ctrl"] if n.startswith("ctrl") else C["diffusion"] for n, _ in rows]
    ax.bar(range(len(rows)), [v for _, v in rows], color=cols)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([n.replace("diff_", "").replace("ctrl_", "ctrl ") for n, _ in rows], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("twin shift (SD of twin margins)"); style(ax)
    ax.set_title("Diffusion: biased models (blue) vs matched no-bias controls (grey) scored on the same biased test images; the control shift is the null level", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "f12_controls_twin.png", dpi=170); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (fig_twin_shift, fig_baselines, fig_partial, fig_reliability_and_spectrum, fig_stability, fig_brains, fig_controls_twin):
        try:
            fn(); print("ok", fn.__name__)
        except Exception as e:  # keep going, report
            print("FAILED", fn.__name__, repr(e)[:150])


if __name__ == "__main__":
    main()
