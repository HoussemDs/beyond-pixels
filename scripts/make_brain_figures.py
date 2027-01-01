"""Brain figures of both papers on the full-resolution scans. Run: .venv/bin/python scripts/make_brain_figures.py
x0_bias_locations: one subject without and with the bias, near and far location.
x1_twin_triplet: image, twin and exact difference in three planes, and the decision margins of two models.
f5_brains: mean explanation maps of models with and without the bias.
a3_subjects: single-subject maps at three levels of reliance.
Maps and the bias support E live on the VAE latent grid and are upsampled by 8 for display."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_hero_figures as H  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from paper_style import BLUE, GREY, ROOT, SKY, W, panel, save  # noqa: E402

KAG = ROOT / "outputs" / "kaggle"
BIASED = "*/xai2-s0/outputs/xai_diff_r095_d0_s0/diffusion_maps.npz"
CONTROL = "*/xai-g1/outputs/xai_ctrl_n740_d0_s0/diffusion_maps.npz"
CNN_BIASED = "*/xai2-s0/outputs/xai_cnn_r095_d0_s0/cnn_maps.npz"
CNN_CONTROL = "*/xai-g2/outputs/xai_cnn_ctrl_n740_s0/cnn_maps.npz"
BOX = "#E69F00"
CYAN = "#00E5FF"


def first(pat):
    r = sorted(KAG.glob(pat))
    assert r, pat
    return r[0]


def centroid(e):
    return [int(round(np.average(np.arange(e.shape[a]), weights=(e ** 2).sum(tuple(k for k in range(3) if k != a))))) for a in range(3)]


def plane(a, axis, c):
    return np.rot90(np.take(a, c[axis], axis))


def square(img, ref, side):
    """Crop or pad img to side x side, centred on the brain of ref (same shape as img)."""
    ys, xs = np.nonzero(ref > 0)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    pad = np.pad(img, side)
    return pad[cy + side - side // 2: cy + side + side // 2, cx + side - side // 2: cx + side + side // 2]


def bare(ax, color=None):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(color is not None)
        if color:
            sp.set_color(color); sp.set_linewidth(1.8)


def heat(ax, base, data, vmax, cmap="inferno", gamma=1.0):
    H.brain(ax, base)
    d = np.where(base > 0, np.clip(data / vmax, 0, 1) ** gamma, 0)
    ax.imshow(d, cmap=cmap, vmin=0, vmax=1, alpha=np.clip(d / 0.45, 0, 0.92), interpolation="bilinear")


def outline(ax, e, color=CYAN, lw=0.8, frac=0.25, vmax=None):
    ax.contour(e, levels=[frac * (e.max() if vmax is None else vmax)], colors=color, linewidths=lw)


def x0_locations():
    """Can you see it? Coronal slice through each bias, with an inset magnified on the changed region."""
    none = H.volume("no")
    rows = [("near", "near location", H.VOXEL), ("far", "far location", None)]
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.3))
    fig.subplots_adjust(left=0.035, right=1, top=0.94, bottom=0.002, wspace=0.02, hspace=0.03)
    for r, (split, name, vox) in enumerate(rows):
        vol = H.volume(split)
        if vox is None:
            vox = centroid(np.abs(vol - none))
        bias, base = plane(vol, 1, vox), plane(none, 1, vox)
        d = bias - base
        col, row = vox[0], 154 - vox[2]
        h = 24
        x0, x1 = int(np.clip(col - h, 0, 173 - 2 * h)), int(np.clip(col - h, 0, 173 - 2 * h)) + 2 * h
        y0 = int(np.clip(row - h, 0, 155 - 2 * h)); y1 = y0 + 2 * h
        for j, img in enumerate((base, bias, None)):
            a = ax[r, j]
            if img is None:
                im = H.diff_overlay(a, base, d, 250)
            else:
                H.brain(a, img)
            bare(a)
            a.set_xlim(-28, 172); a.set_ylim(154, 0)
            a.set_facecolor("black")
            a.add_patch(plt.Rectangle((x0, y0), 2 * h, 2 * h, fill=False, ec=BOX, lw=0.9))
            ins = a.inset_axes([0.0, 0.0, 0.37, 0.37 * 200 / 154])
            if img is None:
                H.diff_overlay(ins, base, d, 250)
            else:
                H.brain(ins, img)
            ins.set_xlim(x0, x1); ins.set_ylim(y1, y0); bare(ins, BOX)
        ax[r, 0].set_ylabel(name, fontsize=9.5, fontweight="bold")
    ax[0, 0].text(-24, 8, "R", color="white", fontsize=8, va="top")
    for j, t in enumerate(("Without the bias", "With the bias", "Exact difference")):
        ax[0, j].set_title(t, fontsize=9.5, pad=3)
    cax = ax[1, 2].inset_axes([0.62, 0.06, 0.34, 0.035])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=im.norm, cmap=im.cmap), cax=cax, orientation="horizontal", ticks=[-250, 0, 250])
    cb.ax.tick_params(labelsize=6, length=2, pad=1, colors="white"); cb.outline.set_edgecolor("white"); cb.outline.set_linewidth(0.5)
    save(fig, "x0_bias_locations")


def x1_twin_triplet():
    """Median-reliance conflicting subject (rule): raw image, twin and difference, and both models' margins."""
    db, dc = np.load(first(BIASED), allow_pickle=True), np.load(first(CONTROL), allow_pickle=True)
    names = [str(n) for n in db["names"]]
    cand = [i for i in range(len(names)) if db["bias"][i] == 1 and db["labels"][i] == 0]
    R = np.array([float(db["score_own"][i] - db["score_paired"][i]) for i in cand])
    i = cand[int(np.argsort(R)[len(R) // 2])]
    nm = names[i]
    assert nm == H.SUBJECT, nm
    j = [str(n) for n in dc["names"]].index(nm)
    own, twin = H.volume("near"), H.volume("no")
    e = H.upsample(db["bias_energy"][i].reshape(22, 27, 20))
    c = centroid(e)
    fig = plt.figure(figsize=(W, 4.5))
    gs = fig.add_gridspec(3, 3, left=0.035, right=0.645, top=0.91, bottom=0.005, wspace=0.02, hspace=0.02)
    axes = []
    for r, (axis, view) in enumerate(((0, "sagittal"), (1, "coronal"), (2, "axial"))):
        a_, b_ = plane(own, axis, c), plane(twin, axis, c)
        sq = lambda x: square(x, b_, 200)
        a_, b_ = sq(a_), sq(b_)
        for k, head in enumerate(("Image with the bias", "Its bias-free twin", "Difference")):
            ax = fig.add_subplot(gs[r, k]); axes.append(ax)
            if k == 2:
                H.diff_overlay(ax, b_, a_ - b_, 250)
            else:
                H.brain(ax, a_ if k == 0 else b_)
            bare(ax)
            if r == 0:
                ax.set_title(head, fontsize=9, pad=3)
            if k == 0:
                ax.set_ylabel(view, fontsize=8.5)
    ax = fig.add_axes([0.755, 0.24, 0.24, 0.56])
    sd_b = float(np.std(db["score_paired"][db["bias"] == 1].astype(float)))
    sd_c = float(np.std(dc["score_paired"][dc["bias"] == 1].astype(float)))
    mb = [float(db["score_own"][i]) / sd_b, float(db["score_paired"][i]) / sd_b]
    mc = [float(dc["score_own"][j]) / sd_c, float(dc["score_paired"][j]) / sd_c]
    xs = np.array([0, 1.0, 2.6, 3.6])
    ax.bar(xs, mb + mc, color=[BLUE, SKY, GREY, "#bdbdbd"], width=0.85)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(xs, ["image", "twin", "image", "twin"], fontsize=7.5)
    top = max(abs(v) for v in mb + mc) * 1.25
    ax.set_ylim(-top * 1.12, top * 1.12); ax.set_xlim(-0.65, 4.25)
    ax.set_ylabel("decision margin (SD)", fontsize=8.5); ax.grid(axis="x", visible=False); ax.tick_params(axis="x", length=0)
    tr = ax.get_xaxis_transform()
    for x, name, color, m in ((0.5, "trained with\nthe bias", BLUE, mb), (3.1, "never saw\nthe bias", "#555555", mc)):
        ax.text(x, -0.11, name, ha="center", va="top", fontsize=8, color=color, fontweight="bold", transform=tr)
        ax.text(x, top, f"R = {m[0] - m[1]:+.2f}".replace("-", "−"), ha="center", fontsize=8, fontweight="bold", color=color)
    ax.set_title("Same subject, two models", fontsize=9)
    panel(axes[0], "a", -0.1, 1.13); panel(ax, "b")
    save(fig, "x1_twin_triplet")


def f5_brains():
    """Mean |map| over the 68 conflicting bias subjects, strongest near bias; one colour scale per model family."""
    import make_all_figures as M
    specs = [("Diffusion,\nwith the bias", BIASED), ("Diffusion,\nnever saw it", CONTROL),
             ("CNN IG,\nwith the bias", CNN_BIASED), ("CNN IG,\nnever saw it", CNN_CONTROL)]
    maps = [H.mean_map(first(p)) for _, p in specs]
    e = maps[0][1]
    D = H.upsample((np.load(ROOT / "data" / "masks" / "disease_grid.npy") >= 0.25).astype(float))
    c = centroid(e)
    vol = H.volume("near")
    vmax = []
    for pair in (maps[:2], maps[2:]):
        v = max(np.percentile(m[vol > 0], 99.5) for m, _ in pair)
        vmax += [v, v]
    print("f5 scales", ["%.2e" % v for v in vmax])
    fig, ax = plt.subplots(3, 5, figsize=(W, 4.55))
    fig.subplots_adjust(left=0.03, right=1, top=0.895, bottom=0.075, wspace=0.02, hspace=0.02)
    for r, (axis, view) in enumerate(((0, "sagittal"), (1, "coronal"), (2, "axial"))):
        base = plane(vol, axis, c)
        sq = lambda x: square(x, base, 196)
        b, e_, d_ = sq(base), sq(plane(e, axis, c)), sq(plane(D, axis, c))
        H.brain(ax[r, 0], b)
        outline(ax[r, 0], e_, lw=1.2, vmax=e.max())
        ax[r, 0].contour(d_, levels=[0.5], colors="#FFA500", linewidths=1.2)
        bare(ax[r, 0]); ax[r, 0].set_ylabel(view, fontsize=8.5)
        for k, (m, _) in enumerate(maps, start=1):
            heat(ax[r, k], b, sq(plane(m, axis, c)), vmax[k - 1])
            outline(ax[r, k], e_, vmax=e.max())
            bare(ax[r, k])
    for k, t in enumerate(["Bias (cyan) and\ndisease (orange)"] + [t for t, _ in specs]):
        ax[0, k].set_title(t, fontsize=8.5, pad=3, fontweight="bold" if k else "normal")
    cax = fig.add_axes([0.42, 0.04, 0.25, 0.02])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="inferno"), cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["low", "high"], fontsize=7); cb.ax.tick_params(length=0, pad=1); cb.outline.set_linewidth(0.5)
    fig.text(0.41, 0.05, "mean attribution", ha="right", va="center", fontsize=7.5)
    fig.text(0.68, 0.05, "one scale per model family", ha="left", va="center", fontsize=7.5)
    save(fig, "f5_brains")


def a3_subjects():
    """Conflicting bias subjects at the 25th, 50th and 75th percentile of the diffusion reliance R (rule-chosen)."""
    pd_b = np.load(first(BIASED), allow_pickle=True)
    pd_c = np.load(first(CONTROL), allow_pickle=True)
    pc = np.load(first(CNN_BIASED), allow_pickle=True)
    nd, nc = [str(n) for n in pd_b["names"]], [str(n) for n in pc["names"]]
    ncc = [str(n) for n in pd_c["names"]]
    cpos = {n: i for i, n in enumerate(nc)}
    cand = [i for i in range(len(nd)) if pd_b["bias"][i] == 1 and pd_b["labels"][i] == 0 and nd[i] in cpos]
    R = np.array([float(pd_b["score_own"][i] - pd_b["score_paired"][i]) for i in cand])
    order = np.argsort(R)
    pick = [cand[order[int(q * (len(cand) - 1))]] for q in (0.25, 0.5, 0.75)]
    sd = float(np.std(pd_b["score_paired"][pd_b["bias"] == 1].astype(float)))
    sdc = float(np.std(pd_c["score_paired"][pd_c["bias"] == 1].astype(float)))
    brain_all, row = H_brain()

    def dmap(d, k, name):
        m = np.where(brain_all[row[name]], np.abs(d["own"][k].astype(np.float32).mean(0)), 0)
        return H.upsample(m / m.sum())

    fig, ax = plt.subplots(3, 5, figsize=(W, 4.75))
    fig.subplots_adjust(left=0.085, right=1, top=0.905, bottom=0.005, wspace=0.02, hspace=0.03)
    for r, i in enumerate(pick):
        nm = nd[i]
        own, twin = H.volume("near", nm), H.volume("no", nm)
        e = H.upsample(pd_b["bias_energy"][i].reshape(22, 27, 20))
        c = centroid(e)
        base = plane(own, 1, c)
        sq = lambda x: square(x, base, 180)
        b, t, e_ = sq(base), sq(plane(twin, 1, c)), sq(plane(e, 1, c))
        H.diff_overlay(ax[r, 0], t, b - t, 250)
        cnn = np.where(brain_all[row[nm]], pc["abs_own"][cpos[nm]].reshape(22, 27, 20), 0)
        other = pick[(r + 1) % 3]
        maps = [dmap(pd_b, i, nm), dmap(pd_c, ncc.index(nm), nm), H.upsample(cnn / cnn.sum()), dmap(pd_b, other, nd[other])]
        views = [sq(plane(m, 1, c)) for m in maps]
        shared = max(np.percentile(views[k][b > 0], 99.5) for k in (0, 1, 3))
        for k, v in enumerate(views):
            heat(ax[r, k + 1], b, v, np.percentile(v[b > 0], 99.5) if k == 2 else shared, gamma=0.7)
            outline(ax[r, k + 1], e_, vmax=e.max())
        for a in ax[r]:
            bare(a)
        j = ncc.index(nm)
        rb = float(pd_b["score_own"][i] - pd_b["score_paired"][i]) / sd
        rc = float(pd_c["score_own"][j] - pd_c["score_paired"][j]) / sdc
        ax[r, 0].set_ylabel(f"{['25th', '50th', '75th'][r]} percentile\n$R$ = {rb:.2f} SD\n(never saw: {rc:.2f})".replace("-", "−"), fontsize=7.5)
    heads = ["The bias\n(exact difference)", "Diffusion map,\nwith the bias", "Diffusion map,\nnever saw it", "CNN IG,\nwith the bias", "Diffusion map of\nanother subject"]
    for k, t in enumerate(heads):
        ax[0, k].set_title(t, fontsize=8.5, pad=3)
    save(fig, "a3_subjects")


def H_brain():
    import xai_metrics as X
    return X._BR["brain"].reshape(-1, 22, 27, 20), X.BRAIN_ROW


if __name__ == "__main__":
    for fn in (x0_locations, x1_twin_triplet, f5_brains, a3_subjects):
        fn()
