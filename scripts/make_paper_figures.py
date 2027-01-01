"""Publication figures for the papers from SAVED artifacts only (CPU, seconds). Run: .venv/bin/python scripts/make_paper_figures.py
Outputs docs/paper_fig/*.svg (vector, text readable at print size: base font 8 pt, wide figures 7.0 in, narrow 3.4 in).
Conventions: bias strength is written phi everywhere (the correlation between class and bias label in training: 0.43 full split, 0.80, 0.95);
E = exact bias support (latent energy of own minus twin); latent analyses see about 67 percent of the bias amplitude (stated in captions).
Colour-blind safe palette; diffusion blue, CNN orange, controls and baselines grey."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import paper_style as PS  # noqa: E402  (palette, rcParams, save: single style for all figures)
from paper_style import BLUE, ORANGE, GREY, SKY, RED, GREEN, W, N, OUT, panel, save  # noqa: E402

A = ROOT / "outputs" / "analysis" / "xai_cpu"
KAG = ROOT / "outputs" / "kaggle"
PHI = {"full": 0.43, "r0.80": 0.80, "r0.95": 0.95, "n800": 0.80, "n740": 0.95}


def manifest_gaps():
    m = pd.read_csv(ROOT / "outputs" / "manifest.csv")
    m = m[(m.usable == "yes")].copy()
    m = m[(m.family == "cnn") | m.selection.str.contains("final")]  # diffusion: final EMA step only; CNN: matched-val selected epoch
    g = m.gap.astype(float)
    m["gap_pts"] = g * (100 if g.abs().max() <= 1.5 else 1)
    return m.drop_duplicates(["family", "protocol", "scenario", "subset", "draw", "train_seed"])


def control_shift():
    rows = []
    for f in sorted(glob.glob(str(KAG / "*" / "xai-g1" / "outputs" / "xai_ctrl_*" / "diffusion_maps.npz"))):
        d = np.load(f, allow_pickle=True); bi = d["bias"] == 1
        so, sp = d["score_own"][bi].astype(float), d["score_paired"][bi].astype(float)
        nm = Path(f).parent.name.replace("xai_ctrl_", "")
        rows.append({"cell": "full" if nm.startswith("full") else "n740", "shift": float((so - sp).mean() / sp.std()), "name": nm})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure 1: design schematic
def mean_ci(v):
    """Mean and 95% t-interval over seeds (n small, so t, not normal)."""
    v = np.asarray(v, float); n = len(v)
    T = {1: np.nan, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}
    h = T.get(n, 1.96) * v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return v.mean(), h


# ---------------------------------------------------------------- figure 2: dose-response and twin shift
def fig_dose():
    m = manifest_gaps()
    tw_all = pd.read_csv(A / "twin" / "per_run.csv")
    tw = tw_all[tw_all.scenario == "near_bias"]
    fig, axs = plt.subplots(2, 2, figsize=(W, 5.6), gridspec_kw={"height_ratios": [1, 1]})
    ax = axs[0]
    nb, cb = m[m.scenario == "near_bias"], m[m.scenario == "no_bias"]
    FAM = (("diffusion", "v1", BLUE, -0.012, "Diffusion"), ("cnn", "v2", ORANGE, 0.012, "CNN"))
    for fam, var, col, off, lab in FAM:
        s = nb[(nb.family == fam) & (nb.protocol == var) & nb.subset.isin(["full", "r0.80", "r0.95"])]
        ax[0].scatter(s.subset.map(PHI) + off, s.gap_pts, s=16, color=col, alpha=.85, label=lab, zorder=3)
        mean = s.groupby("subset").gap_pts.mean()
        ax[0].plot([PHI[k] + off for k in mean.index], mean.values, color=col, lw=1)
    for fam, var, col, off, lab in FAM:
        c = cb[(cb.family == fam) & (cb.protocol == var)]
        ax[0].scatter(c.subset.map(PHI) + off * 2.2, c.gap_pts, s=14, marker="s", color=GREY, alpha=.8, zorder=3, label="Matched no-bias models" if fam == "diffusion" else None)
    ax[0].axhline(0, color="k", lw=.6); ax[0].set_xlabel("Training bias strength φ (near location)"); ax[0].set_ylabel("Gap (points)")
    ax[0].set_xticks([0.43, 0.8, 0.95]); ax[0].legend(frameon=False, loc="upper left"); panel(ax[0], "a")
    d = tw[(tw.subset.isin(["full", "r0.80", "r0.95"])) & (((tw.family == "diffusion") & (tw.variant == "v1")) | ((tw.family == "cnn") & (tw.variant == "v2")))].drop_duplicates(["family", "subset", "draw", "seed"])
    for fam, var, col, off, lab in FAM:
        s = d[d.family == fam]
        ax[1].scatter(s.subset.map(PHI) + off, s.shift_z_mean, s=16, color=col, alpha=.85, label=lab, zorder=3)
        mean = s.groupby("subset").shift_z_mean.mean()
        ax[1].plot([PHI[k] + off for k in mean.index], mean.values, color=col, lw=1)
    cs = control_shift()
    if len(cs):
        ax[1].scatter(cs.cell.map(PHI) - 0.026, cs["shift"], s=14, marker="s", color=GREY, alpha=.9, zorder=3, label="Diffusion trained without the bias")
    ax[1].set_xlabel("Training bias strength φ (near location)"); ax[1].set_ylabel("Twin shift (SD of twin margins)"); ax[1].set_xticks([0.43, 0.8, 0.95]); ax[1].legend(frameon=False, loc="upper left"); panel(ax[1], "b")
    # lower row: same full training set, two bias locations
    X = {"near_bias": 0, "far_bias": 1, "no_bias": 2}
    LAB = ["Near\nlocation", "Far\nlocation", "No bias\n(control)"]
    for fam, var, col, off, lab in FAM:
        s = m[(m.family == fam) & (m.protocol == var) & (m.subset == "full") & m.scenario.isin(list(X))].drop_duplicates(["scenario", "draw", "train_seed"])
        s = s[(s.scenario != "no_bias") | (s.draw == 0)]
        axs[1][0].scatter(s.scenario.map(X) + off * 12, s.gap_pts, s=22, color=col, alpha=.85, label=lab, zorder=3)
        for k_, g_ in s.groupby("scenario"):
            mu, h_ = mean_ci(g_.gap_pts)
            axs[1][0].errorbar([X[k_] + off * 12], [mu], yerr=None if np.isnan(h_) else [h_], fmt="_", ms=14, mew=2, color=col, capsize=3, lw=1.2, zorder=4)
        t = tw_all[(tw_all.family == fam) & (tw_all.variant == var) & (tw_all.subset == "full") & (tw_all.draw == 0) & tw_all.scenario.isin(["near_bias", "far_bias"])].drop_duplicates(["scenario", "seed"])
        axs[1][1].scatter(t.scenario.map(X) + off * 12, t.shift_z_mean, s=22, color=col, alpha=.85, label=lab, zorder=3)
        for k_, g_ in t.groupby("scenario"):
            mu, h_ = mean_ci(g_.shift_z_mean)
            axs[1][1].errorbar([X[k_] + off * 12], [mu], yerr=None if np.isnan(h_) else [h_], fmt="_", ms=14, mew=2, color=col, capsize=3, lw=1.2, zorder=4)
    if len(cs):
        c0 = cs[cs.cell == "full"]
        axs[1][1].scatter([2] * len(c0), c0["shift"], s=22, marker="s", color=GREY, alpha=.9, zorder=3)
    for a_, yl, ltr in ((axs[1][0], "Gap (points)", "c"), (axs[1][1], "Twin shift (SD of twin margins)", "d")):
        a_.set_xticks([0, 1, 2]); a_.set_xticklabels(LAB); a_.set_xlim(-0.5, 2.5); a_.set_ylabel(yl); panel(a_, ltr)
    axs[1][0].axhline(0, color="k", lw=.6); axs[1][0].legend(frameon=False, loc="upper right", ncol=1); axs[1][0].set_xlabel("Full training set (mean, 95% t-interval)")
    axs[1][1].set_xlabel("Full training set (mean, 95% t-interval)")
    fig.tight_layout(); save(fig, "f2_dose_twin")


# ---------------------------------------------------------------- figure 3: CNN arms
def fig_arms():
    m = manifest_gaps()
    nb = m[(m.scenario == "near_bias") & (m.subset == "r0.95")]
    c = nb[(nb.family == "cnn")]
    P = lambda *k: c[c.protocol.isin(k)]
    rows = [("CNN base (3 draws)", P("v2")), ("+ augmentation", P("v2-aug")), ("+ dropout", P("v2-dropout")), ("+ stab (EMA, label smoothing)", P("v2-stab-bnfix")),
            ("+ dropout + stab", P("v2-dropstab-bnfix")), ("+ augmentation + stab", P("v2-augstab-bnfix")), ("+ augmentation + dropout", P("v2-augdrop")),
            ("all three", P("v2-all-bnfix")), ("diffusion (3 draws)", nb[(nb.family == "diffusion") & (nb.protocol == "v1")])]
    fig, ax = plt.subplots(figsize=(W * 0.8, 3.5))
    for i, (lab, s) in enumerate(rows):
        dif = lab.startswith("diffusion"); col = BLUE if dif else ORANGE
        y = np.full(len(s), i) + np.linspace(-0.15, 0.15, max(len(s), 1))[:len(s)]
        a_ = s.acc_all.astype(float); coll = (a_ * (100 if a_.max() <= 1.5 else 1) < 60).values
        ax.scatter(s.gap_pts[~coll], y[~coll], s=22, facecolor="none" if dif else col, edgecolor=col, alpha=.9, zorder=3)
        if coll.any():
            ax.scatter(s.gap_pts[coll], y[coll], s=30, marker="x", color=RED, zorder=4)
        if len(s):
            ax.plot([s.gap_pts.mean()] * 2, [i - .3, i + .3], color="k", lw=1.2, zorder=2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{r[0]}  (n = {len(r[1])})" for r in rows]); ax.invert_yaxis(); ax.axvline(0, color="k", lw=.6)
    ax.scatter([], [], marker="x", color=RED, label="did not learn (acc < 60)"); ax.plot([], [], color="k", lw=1.2, label="mean"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_xlabel("Gap at φ 0.95, near location (points); one dot per seed or draw")
    save(fig, "f3_arms")


# ---------------------------------------------------------------- figure 4: controls
def fig_controls():
    rows = []
    for f in sorted(glob.glob(str(KAG / "*" / "xai-g1" / "outputs" / "xai_*" / "diffusion_maps.npz"))) + sorted(glob.glob(str(KAG / "*" / "xai2-s*" / "outputs" / "xai_diff_*" / "diffusion_maps.npz"))):
        d = np.load(f, allow_pickle=True); bi = d["bias"] == 1
        so, sp = d["score_own"][bi].astype(float), d["score_paired"][bi].astype(float)
        rows.append((Path(f).parent.name.replace("xai_", ""), float((so - sp).mean() / sp.std())))
    def lab(n):
        n = n.replace("diff_", "").replace("ctrl_", "")
        table = {"full_s0": "0.43\nseed 0", "full_s1": "0.43\nseed 1", "r095_d0_s0": "0.95\ndraw 0\nseed 0", "n740_d0_s0": "0.95\ndraw 0\nseed 0", "r095_d0_s1": "0.95\ndraw 0\nseed 1", "n740_d0_s1": "0.95\ndraw 0\nseed 1",
                 "r095_d1_s0": "0.95\ndraw 1\nseed 0", "n740_d1_s0": "0.95\ndraw 1\nseed 0", "r095_d2_s0": "0.95\ndraw 2\nseed 0", "n740_d2_s0": "0.95\ndraw 2\nseed 0"}
        return table.get(n, n)
    ctrl = sorted([r for r in rows if r[0].startswith("ctrl")], key=lambda r: ("full" not in r[0], r[0])); bia = sorted([r for r in rows if not r[0].startswith("ctrl")], key=lambda r: ("full" not in r[0], r[0]))
    fig, ax = plt.subplots(figsize=(W, 3.0))
    xs = list(range(len(bia))) + [len(bia) + 0.8 + i for i in range(len(ctrl))]
    ax.bar(xs, [v for _, v in bia] + [v for _, v in ctrl], color=[BLUE] * len(bia) + [GREY] * len(ctrl), width=0.75)
    ax.set_xticks(xs); ax.set_xticklabels([lab(n) for n, _ in bia + ctrl], fontsize=7)
    ax.set_ylabel("twin shift (SD of twin margins)"); ax.grid(axis="x", alpha=0)
    top = max(v for _, v in rows) * 1.08
    ax.text((len(bia) - 1) / 2, top, "trained with the bias", ha="center", fontsize=8, color=BLUE, fontweight="bold")
    ax.text(len(bia) + 0.8 + (len(ctrl) - 1) / 2, top, "trained without the bias (null level)", ha="center", fontsize=8, color="#555555", fontweight="bold")
    ax.set_xlabel("training bias strength φ, subsample draw and seed")
    ax.set_ylim(0, top * 1.12)
    save(fig, "f4_controls")


# ---------------------------------------------------------------- figure 5: brain maps
def fig_brains_wide():
    """Landscape variant for slides: columns = anatomy and the maps, rows = sagittal, coronal, axial."""
    import make_all_figures as M
    import xai_metrics as X
    from matplotlib import cm
    brain_all, row = X._BR["brain"], X.BRAIN_ROW
    common = brain_all.mean(0) >= 0.9
    D = np.load(ROOT / "data" / "masks" / "disease_grid.npy") >= 0.25
    def first(pat):
        r = sorted(glob.glob(str(KAG / pat)))
        return r[0] if r else None
    spec = [("diffusion,\nbiased model", "*/xai2-s0/outputs/xai_diff_r095_d0_s0/diffusion_maps.npz"),
            ("diffusion, matched\nmodel without bias", "*/xai-g1/outputs/xai_ctrl_n740_d0_s0/diffusion_maps.npz"),
            ("CNN IG,\nbiased model", "*/xai2-s0/outputs/xai_cnn_r095_d0_s0/cnn_maps.npz"),
            ("CNN IG, matched\nmodel without bias", "*/xai-g2/outputs/xai_cnn_ctrl_n740_s0/cnn_maps.npz")]
    maps = [(t, M._mean_abs_map(first(p), brain_all, row)) for t, p in spec if first(p)]
    E = maps[0][1][1]; Em = E >= 0.25 * E.max()
    c = [int(round(np.average(np.indices(E.shape)[a], weights=E))) for a in range(3)]
    outline, emask, dmask = (M._slice_views(v.astype(float), c) for v in (common, Em, D))
    ncol = len(maps) + 1
    fig, ax = plt.subplots(3, ncol, figsize=(W * 1.15, 4.6))
    names = ["sagittal", "coronal", "axial"]
    for j in range(3):
        a = ax[j, 0]; a.imshow(outline[j], cmap="gray_r", vmin=0, vmax=2, origin="lower")
        a.contour(emask[j], levels=[0.5], colors="#00BFFF", linewidths=1.4); a.contour(dmask[j], levels=[0.5], colors="#FFA500", linewidths=1.4)
        ax[j, 0].set_ylabel(names[j], fontsize=9)
    ax[0, 0].set_title("anatomy: bias support E (blue),\ndisease atlas (orange)", fontsize=8)
    for i, (ttl, m) in enumerate(maps, start=1):
        vol = m[0]; views = M._slice_views(vol, c); vmax = np.percentile(vol[common], 99.5)
        for j in range(3):
            a = ax[j, i]; a.imshow(outline[j], cmap="gray_r", vmin=0, vmax=3, origin="lower")
            a.imshow(np.ma.masked_where(outline[j] < 0.5, views[j]), cmap="magma", vmin=0, vmax=vmax, origin="lower"); a.contour(emask[j], levels=[0.5], colors="#00BFFF", linewidths=1.1)
        ax[0, i].set_title(ttl, fontsize=8)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(top=0.84, hspace=0.04, wspace=0.04)
    sm = cm.ScalarMappable(cmap="magma", norm=matplotlib.colors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.04, aspect=50)
    cb.set_label("mean attribution relative to the row-model's 99.5th percentile (each map has its own scale)", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    save(fig, "s5_brains_wide")


# ---------------------------------------------------------------- figure 6: baselines
def fig_baselines():
    s = pd.read_csv(A / "baselines" / "summary.csv")
    maps = [("model:native", "diffusion map"), ("model:ig", "CNN IG"), ("model:gradcam", "CNN Grad-CAM"), ("base:shuffled_subject", "another subject's map"), ("base:z_mag", "latent magnitude"),
            ("base:local_var", "local variance"), ("base:random_smooth", "smoothed random")]
    fig, ax = plt.subplots(1, 3, figsize=(W, 3.1), sharey=True)
    for k, (col, ttl) in enumerate((("auroc", "localisation AUROC"), ("mass", "mass in E"), ("mass_over_mirror", "mass E / mirror"))):
        a = ax[k]
        for i, (m, _) in enumerate(maps):
            colr = BLUE if m == "model:native" else (ORANGE if m in ("model:ig", "model:gradcam") else (RED if m == "base:shuffled_subject" else GREY))
            for cell, mk in (("r095", "o"), ("full", "^")):
                v = s[(s.run.str.contains(cell)) & (s["map"] == m) & ~s.run.str.contains("ctrl")][col]
                yy = i + (-0.15 if cell == "r095" else 0.15)
                if len(v) > 1:
                    a.plot([v.min(), v.max()], [yy, yy], color=colr, lw=1.6, alpha=.45, solid_capstyle="round")  # range over runs
                a.scatter(v, np.full(len(v), yy), s=16, color=colr, marker=mk, alpha=.85, label=("φ 0.95 (circles)" if cell == "r095" else "full split (triangles)") if (k == 0 and i == 0) else None)
                if len(v):
                    a.plot([v.mean()] * 2, [yy - 0.12, yy + 0.12], color="k", lw=1.2)  # run mean
        a.set_title(ttl)
        if col == "mass_over_mirror":
            a.axvline(1, color="k", lw=.6, ls="--")
        if col == "auroc":
            a.axvline(0.5, color="k", lw=.6, ls="--")
    ax[0].set_yticks(range(len(maps))); ax[0].set_yticklabels([t for _, t in maps]); ax[0].invert_yaxis()
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    for a, l in zip(ax, "abc"):
        panel(a, l)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "f6_baselines")


# ---------------------------------------------------------------- figure 7: subject-level association
def fig_partial():
    d = pd.read_csv(A / "report_v10" / "partial_multi.csv")
    d = d[d.metric.str.contains("signedmass")]
    covs = ["E", "E+label+S+D", "E | label=0 (conflicting)", "E | label=1 (aligned)"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.2), sharey=True)
    for k, (suffix, ttl) in enumerate((("r095_d0", "φ 0.95"), ("full", "full split (φ 0.43)"))):
        a = ax[k]
        for fam, col in (("diffusion", BLUE), ("cnn", ORANGE)):
            for sd, mk in (("0", "o"), ("1", "s")):
                s = d[(d.family == fam) & d.cell.str.endswith(suffix) & (d.seed.astype(str) == sd)].set_index("covariates").reindex(covs)
                x = np.arange(len(covs)) + (0.2 if fam == "cnn" else -0.2) + (0.08 if sd == "1" else 0)
                a.errorbar(x, s.partial_rho, yerr=[s.partial_rho - s.lo, s.hi - s.partial_rho], fmt=mk, ms=5.5, capsize=2, color=col, lw=1.2, label=f"{fam} seed {sd}")
        cp = pd.read_csv(A / "report_v10" / "control_partial.csv")
        cc = cp[cp.run.str.startswith("cnn_ctrl_full" if suffix == "full" else "cnn_ctrl_n740")]
        cp = cp[cp.run.str.startswith("ctrl_full") if suffix == "full" else cp.run.str.startswith("ctrl_n740")]
        cmap = {"E": 0, "E+label+S+D": 1, "E | conflicting": 2, "E | aligned": 3}
        a.scatter([cmap[c_] + 0.38 for c_ in cc.covariates], cc.partial_rho, marker="D", s=30, facecolor="none", edgecolor=GREY, lw=1.3, zorder=1, label="CNN matched model without bias (80 subjects)" if k == 0 else None)
        a.scatter([cmap[c_] for c_ in cp.covariates], cp.partial_rho, marker="D", s=28, color=GREY, alpha=.8, zorder=1, label="matched model without bias (each control)" if k == 0 else None)
        a.axhline(0, color="k", lw=.6); a.set_xticks(range(len(covs))); a.set_xticklabels(["given E", "given E, class,\nanatomy, disease", "conflicting\nsubjects", "aligned\nsubjects"], fontsize=7)
        a.set_title(ttl); panel(a, "ab"[k])
    ax[0].set_ylabel("partial Spearman: signed mass\nvs causal reliance")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.11, 1, 1)); save(fig, "f7_partial_groups")


# ---------------------------------------------------------------- figure 8: noise bands
def fig_bands():
    d = pd.read_csv(A / "bands" / "bands.csv"); d4 = d[d.family == "4declared"]
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.9))
    for run, g in d4.groupby("run"):
        col = BLUE if run.endswith("s0") else SKY
        ls = "-" if "r095" in run else "--"
        lab = ("φ 0.95" if "r095" in run else "full split") + f" seed {run[-1]}"
        for a, c in zip(ax, ("band_gap_points", "rho_conflicting", "rho_aligned")):
            a.plot(g.band, g[c], ls, marker="o", ms=3, color=col, label=lab if c == "band_gap_points" else None)
    for a, ttl, l in zip(ax, ("gap of the band (points)", "association: conflicting", "association: aligned"), "abc"):
        a.set_title(ttl, pad=8); a.set_xlabel("noise band (0 = low noise)"); a.set_xticks(range(4)); panel(a, l) if l else None
    ax[1].axhline(0, color="k", lw=.6); ax[2].axhline(0, color="k", lw=.6); ax[1].set_ylim(-0.3, 1); ax[2].set_ylim(-0.3, 1); ax[1].set_ylabel("partial Spearman"); ax[0].set_ylabel("accuracy gap (points)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5); save(fig, "f8_bands")


def _bands_split(cols, titles, letters, name, width, ylims=None):
    """Split versions of f8_bands: A gets the gap panel, B gets the attribution panels."""
    d = pd.read_csv(A / "bands" / "bands.csv"); d4 = d[d.family == "4declared"]
    fig, ax = plt.subplots(1, len(cols), figsize=(width, 2.9))
    ax = np.atleast_1d(ax)
    for run, g in d4.groupby("run"):
        col = BLUE if run.endswith("s0") else SKY
        ls = "-" if "r095" in run else "--"
        lab = ("φ 0.95" if "r095" in run else "full split") + f" seed {run[-1]}"
        for a, c in zip(ax, cols):
            a.plot(g.band, g[c], ls, marker="o", ms=3, color=col, label=lab if a is ax[0] else None)
    for a, ttl, l in zip(ax, titles, letters or [""] * len(titles)):
        a.set_title(ttl, pad=8); a.set_xlabel("noise band (0 = low noise)"); a.set_xticks(range(4)); panel(a, l) if l else None
    if cols[0] == "band_gap_points":
        ax[0].set_ylabel("accuracy gap (points)")
    else:
        for a in ax:
            a.axhline(0, color="k", lw=.6); a.set_ylim(-0.3, 1)
        ax[0].set_ylabel("partial Spearman")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2 if len(cols) == 1 else 4, frameon=False, handlelength=3.4, bbox_to_anchor=(0.5, -0.03 if len(cols) > 1 else -0.12))
    fig.tight_layout(rect=(0, 0.08 if len(cols) > 1 else 0.16, 1, 1), w_pad=1.5); save(fig, name)


def fig_bands_gap():
    _bands_split(("band_gap_points",), ("gap of the band (points)",), "", "f8a_band_gap", W * 0.5)


def fig_bands_assoc():
    _bands_split(("rho_conflicting", "rho_aligned"), ("association: conflicting", "association: aligned"), "ab", "f8b_band_assoc", W * 0.75)


def fig_a_flips():
    """Paper A: how often the decision changes when the bias is removed, and worst-group accuracy (twin per_run.csv)."""
    d = pd.read_csv(A / "twin" / "per_run.csv")
    d = d[d.scenario == "near_bias"]
    d = d[((d.family == "diffusion") & (d.variant == "v1")) | ((d.family == "cnn") & (d.variant == "v2"))]
    d = d[d.subset.isin(["full", "r0.80", "r0.95"])]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
    for fam, col, mk, off in (("diffusion", BLUE, "o", -0.012), ("cnn", ORANGE, "s", 0.012)):
        g = d[d.family == fam]
        for a, c in zip(ax, ("flip_rate", "worst_group_acc")):
            a.scatter(g.subset.map(PHI) + off, g[c] * 100, s=14, color=col, marker=mk, alpha=.85, label=fam, zorder=3)
            m = g.groupby(g.subset.map(PHI))[c].mean() * 100
            a.plot(m.index + off, m.values, color=col, lw=.9, zorder=2)
    for a, t, l in zip(ax, ("decisions that change when the bias is removed (%)", "accuracy of the worst class-by-bias group (%)"), "ab"):
        a.set_title(t, fontsize=7.5, pad=8); a.set_xlabel("training bias strength φ"); a.set_xticks([0.43, 0.80, 0.95]); panel(a, l)
    ax[0].set_ylabel("percent of biased test subjects"); ax[1].set_ylabel("percent")
    ax[0].legend(frameon=False)
    fig.tight_layout(); save(fig, "a4_flips")


def fig_a_erasure():
    """Paper A: linear erasure of the bias subspace from the VAE latents (probe on latents)."""
    d = pd.read_csv(A / "erasure" / "erasure.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
    cols = {"bias_subspace": BLUE, "random_subspace": GREY, "noise_subspace": ORANGE}
    labs = {"bias_subspace": "bias direction removed", "random_subspace": "random direction of the same rank", "noise_subspace": "noise direction"}
    for cell, ls in (("near_bias r0.95 d0", "-"), ("near_bias full", "--")):
        for sp in cols:
            g = d[(d.train_cell == cell) & ((d.subspace == sp) | (d.k == 0))].sort_values("k")
            for a, c in zip(ax, ("twin_shift_z", "gap_points")):
                a.plot(g.k, g[c], ls, marker="o", ms=3, color=cols[sp], label=labs[sp] if (cell.endswith("d0") and a is ax[0]) else None)
    for a, t, l in zip(ax, ("twin shift of the linear probe (SD)", "accuracy gap of the linear probe (points)"), "ab"):
        a.set_title(t, fontsize=7.5, pad=8); a.set_xlabel("dimensions removed (k)"); a.set_xticks([0, 1, 2, 4, 8]); panel(a, l)
    ax[0].legend(frameon=False, fontsize=7, title="solid: φ 0.95, dashed: full split", title_fontsize=7)
    fig.tight_layout(); save(fig, "a5_erasure")


def fig_a_equiv():
    """Paper A: CNN minus diffusion gap with 95 and 90 percent intervals, and the equivalence margin."""
    e = pd.read_csv(A / "equivalence" / "equivalence.csv").set_index("cell")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})
    a = ax[0]
    r = e.loc["full"]
    a.axvspan(-3.3, 3.3, color=SKY, alpha=.25, lw=0, label="equivalence margin (3.3)")
    a.errorbar([r.diff_cnn_minus_diffusion], [0], xerr=[[r.diff_cnn_minus_diffusion - r.ci95_lo], [r.ci95_hi - r.diff_cnn_minus_diffusion]], fmt="o", color=BLUE, capsize=3, label="95% interval")
    a.errorbar([r.diff_cnn_minus_diffusion], [0], xerr=[[r.diff_cnn_minus_diffusion - r.ci90_lo], [r.ci90_hi - r.diff_cnn_minus_diffusion]], fmt="none", color=BLUE, lw=3, alpha=.5, label="90% interval")
    a.axvline(0, color="k", lw=.6); a.set_yticks([]); a.set_ylim(-1, 1); a.set_xlim(-8, 8)
    a.set_xlabel("CNN minus diffusion gap, full split (points)"); a.set_title("full split: undecided, not equivalent", fontsize=7.5, pad=8); a.legend(frameon=False, loc="upper left", fontsize=6.5); panel(a, "a")
    b = ax[1]
    for i, c in enumerate(("full", "r0.80", "r0.95", "far_bias full")):
        r = e.loc[c]
        b.errorbar([r.diff_cnn_minus_diffusion], [i], xerr=[[r.diff_cnn_minus_diffusion - r.ci95_lo], [r.ci95_hi - r.diff_cnn_minus_diffusion]], fmt="o" if i < 3 else "s", color=ORANGE if i < 3 else RED, capsize=3)
    b.axvline(0, color="k", lw=.6); b.set_yticks([0, 1, 2, 3]); b.set_yticklabels(["φ 0.43", "φ 0.80", "φ 0.95", "far location\n(full split)"]); b.set_xlabel("CNN minus diffusion gap (points)")
    b.set_title("all cells", fontsize=7.5, pad=8); panel(b, "b")
    fig.tight_layout(); save(fig, "a6_equivalence")


# ---------------------------------------------------------------- appendix figures
def fig_multiverse():
    df = pd.read_csv(A / "multiverse" / "spec.csv")
    fig, ax = plt.subplots(2, 2, figsize=(W, 4.6), sharey=True)
    for i, cell in enumerate(("full", "r095_d0")):
        for j, cn in enumerate(("E", "E+label+S+D")):
            a = ax[i, j]
            for fam, col in (("diffusion", BLUE), ("cnn", ORANGE)):
                s = df[(df.family == fam) & df.cell.str.endswith(cell) & (df.covariates == cn)].sort_values("rho").reset_index(drop=True)
                a.scatter(np.arange(len(s)), s.rho, s=7, color=col, alpha=.7, label=fam)
            a.axhline(0, color="k", lw=.6); a.set_title(("full split" if cell == "full" else "φ 0.95") + ", covariates: " + ("E" if cn == "E" else "E, class, anatomy, disease"), fontsize=8)
    ax[0, 0].legend(frameon=False, fontsize=7); ax[0, 0].set_ylabel("partial correlation"); ax[1, 0].set_ylabel("partial correlation"); ax[1, 0].set_xlabel("pipeline (sorted)"); ax[1, 1].set_xlabel("pipeline (sorted)")
    fig.tight_layout(); save(fig, "a1_multiverse")


def fig_repeat():
    d = pd.read_csv(A / "stability" / "summary.csv")
    d = d[(d.group == "bias") & d.pair.str.contains("seed0_vs_seed1")]
    c = pd.read_csv(A / "mc" / "convergence.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.1))
    lab = [("diffusion" if p.startswith("diffusion") else "CNN") + (" IG" if m.startswith("ig") else " Grad-CAM" if m.startswith("gradcam") else "") + (" full" if "|full|" in p else " φ .95") for p, m in zip(d.pair, d.methods)]
    x = np.arange(len(d))
    ax[0].bar(x - .18, d.spearman_median, .35, color=BLUE, label="per-subject Spearman"); ax[0].bar(x + .18, d.dice64_median, .35, color=ORANGE, label="top-64 overlap (Dice)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(lab, rotation=40, ha="right", fontsize=7); ax[0].legend(frameon=False, fontsize=7, loc="upper left", ncol=1); ax[0].set_ylim(0, 1.25); ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax[0].set_ylabel("seed 0 vs seed 1 (median)"); panel(ax[0], "a")
    for run, g in c.groupby("run"):
        ax[1].plot(g.pairs, 100 * g.gap_sd, "o-", ms=3, lw=1, label=run.replace("diff_", "").replace("r095_d0_s", "φ 0.95 seed ").replace("full_s", "full split seed "))
    ax[1].set_xscale("log", base=2); ax[1].set_xticks([8, 16, 32, 64]); ax[1].set_xticklabels(["8", "16", "32", "64"]); ax[1].set_xlabel("noise pairs used"); ax[1].set_ylabel("SD of the gap over subsets (points)"); ax[1].legend(frameon=False, fontsize=6.5, loc="upper right"); panel(ax[1], "b")
    fig.tight_layout(); save(fig, "a2_repeatability_mc")


def main():
    for fn in (fig_dose, fig_arms, fig_controls, fig_brains_wide, fig_baselines, fig_partial, fig_bands, fig_bands_gap, fig_bands_assoc, fig_a_flips, fig_a_erasure, fig_a_equiv, fig_multiverse, fig_repeat):
        try:
            fn()
        except Exception as e:
            import traceback
            print("FAILED", fn.__name__, repr(e)[:200]); traceback.print_exc(limit=2)


if __name__ == "__main__":
    main()
