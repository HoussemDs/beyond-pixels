"""Figure 1 of each paper, from real scans and saved results. Run: .venv/bin/python scripts/make_hero_figures.py
h2_audit: mean explanation maps of a model with and without the near bias, and three checks over six seeds each.
h1_hero: one test brain with and without the near-location bias (full resolution), their exact difference, and the headline gaps."""
import gzip
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_figures as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from paper_style import BLUE, GREY, ORANGE, ROOT, W, save  # noqa: E402

# conflicting subject with the median reliance (same rule-chosen example as the latent-grid figures)
SUBJECT = "00106_0.951_S_-0.062_D_2.456_B.nii.gz"
VOXEL = (74, 89, 74)  # centroid of the near-location difference (LPS voxel indices)


def volume(split, name=SUBJECT):
    with zipfile.ZipFile(ROOT / "data" / "simba_jamia2024" / f"{split}_bias_test.zip") as z:
        raw = gzip.decompress(z.read(f"test/{name}"))
    return nib.Nifti1Image.from_bytes(raw).get_fdata()


def coronal(a):
    return np.rot90(a[:, VOXEL[1], :])


def brain(ax, img):
    ax.imshow(img, cmap="gray", vmin=0, vmax=850, interpolation="bilinear")


def diff_overlay(ax, base, d, vmax):
    brain(ax, base)
    alpha = np.clip(np.abs(d) / (0.45 * vmax), 0, 1)
    return ax.imshow(d, cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=alpha, interpolation="bilinear")


def gap_runs():
    """Per-run gaps (points) at the strongest near bias and for the matched no-bias models. The headline mean is the
    mean of the draw means (as in the paper), the control mean is over all ten controls per family."""
    m = P.manifest_gaps()
    out = {}
    for fam, proto in (("cnn", "v2"), ("diffusion", "v1")):
        f = m[(m.family == fam) & (m.protocol == proto)]
        near = f[(f.scenario == "near_bias") & (f.subset == "r0.95")]
        near = near[~((fam == "diffusion") & (near.draw.astype(int) == 0) & (near.train_seed.astype(int) > 1))]
        ctrl = f[f.scenario == "no_bias"].gap_pts.to_numpy()
        out[fam] = (near.gap_pts.to_numpy(), near.groupby("draw").gap_pts.mean().mean(), ctrl, ctrl.mean())
    return out


def fig_hero():
    bias, twin = coronal(volume("near")), coronal(volume("no"))
    d = bias - twin
    runs = gap_runs()
    for k, (v, mv, c, mc) in runs.items():
        print(k, len(v), round(mv, 1), len(c), round(mc, 1))

    fig = plt.figure(figsize=(W, 3.35))
    g = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.34, 1.25], height_ratios=[1.3, 1], wspace=0.04, hspace=0.04,
                         left=0.0, right=0.995, top=0.86, bottom=0.165)
    row, col = coronal(np.indices((173, 211, 155))[2])[0, 0] - VOXEL[2], VOXEL[0]
    box = (col - 30, col + 30, row + 24, row - 24)  # x0, x1, y1, y0
    heads = ["With the shortcut", "Same brain without it", "Exact difference"]
    for j, head in enumerate(heads):
        for i in range(2):
            ax = fig.add_subplot(g[i, j])
            if j == 2:
                im = diff_overlay(ax, twin, d, 250)
            else:
                brain(ax, bias if j == 0 else twin)
            ax.axis("off")
            if i == 0 and j == 0:
                ax.text(16, 22, "R", color="white", fontsize=8, va="top")
            if i == 0:
                ax.set_title(head, pad=3, fontsize=9)
                ax.set_xlim(12, 161); ax.set_ylim(150, 12)
                ax.add_patch(plt.Rectangle((box[0], box[3]), box[1] - box[0], box[2] - box[3], fill=False, ec="#E69F00", lw=1))
            else:
                ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
                for s in (ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec="#E69F00", lw=2)),):
                    s.set_clip_on(False)
    cax = fig.add_axes([0.535, 0.082, 0.105, 0.028])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=im.norm, cmap=im.cmap), cax=cax, orientation="horizontal", ticks=[-250, 0, 250])
    cb.ax.tick_params(labelsize=7, length=2, pad=1)
    cb.outline.set_linewidth(0.5)
    fig.text(0.528, 0.075, "intensity\nchange", ha="right", va="bottom", fontsize=7)

    ax = fig.add_subplot(g[:, 4])
    rng = np.random.default_rng(0)
    fmt = lambda x: f"{x:+.1f}".replace("-", "−")
    for x, (fam, c) in enumerate((("cnn", ORANGE), ("diffusion", BLUE))):
        v, mv, ctrl, mc = runs[fam]
        for dx, vals, mean, col, top, size in ((-0.19, v, mv, c, v.max(), 11.5), (0.21, ctrl, mc, GREY, max(ctrl.max(), 0), 8)):
            ax.bar(x + dx, mean, width=0.36, color=col, alpha=0.25, zorder=2)
            ax.hlines(mean, x + dx - 0.18, x + dx + 0.18, color=col, lw=2, zorder=3)
            ax.scatter(x + dx + rng.uniform(-0.09, 0.09, len(vals)), vals, s=11, color=col, edgecolor="white", linewidth=0.35, zorder=4)
            ax.text(x + dx, top + 4, fmt(mean), ha="center", va="bottom", fontsize=size, fontweight="bold", color=col)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks([0, 1], ["CNN", "Latent\ndiffusion"], fontsize=8.5)
    ax.set_ylim(-12, 112); ax.set_xlim(-0.55, 1.55)
    ax.grid(axis="x", visible=False); ax.tick_params(axis="x", length=0)
    ax.set_title("Accuracy gap (points)", pad=3, fontsize=9)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.5)], labels=["trained without\nthe shortcut"], loc="upper right", fontsize=7)
    fig.text(0.005, 0.975, "a", fontsize=11, fontweight="bold", va="top")
    fig.text(0.665, 0.975, "b", fontsize=11, fontweight="bold", va="top")
    save(fig, "h1_hero")


# ---------------------------------------------------------------- paper B figure 1: same maps with and without the bias
def six_seed_paths():
    k = ROOT / "outputs" / "kaggle"
    def one(kernel, name):
        return next(k.glob(f"*/{kernel}/outputs/{name}/diffusion_maps.npz"))
    biased = [one("xai2-s0", "xai_diff_full_s0"), one("xai2-s1", "xai_diff_full_s1")] + [one("xai-diffnear-s25", f"xai_full_s{s}") for s in range(2, 6)]
    control = [one("xai-g1", f"xai_ctrl_full_s{s}") for s in (0, 1)] + [one("xai-diffnear-s25", f"xai_ctrl_full_s{s}") for s in range(2, 6)]
    return biased, control


def seed_stats(path):
    """Localisation AUROC, partial Spearman(signed mass in E, reliance | size of E) and twin shift of one saved run."""
    import xai_metrics as X
    import xai_report_v10 as R10
    z = np.load(path, allow_pickle=True)
    d = X.Z({k: z[k] for k in z.files})
    b = X.bundle_diffusion(d, None, None, path.parent.name)
    df = X.per_subject_table(b)
    total = b["E"].reshape(len(b["names"]), -1).sum(1)[np.where(b["bias"] == 1)[0]]
    assoc = R10.partial_multi(df["native|signedmass_0.25"].to_numpy(), df["R"].to_numpy(), total[:, None])
    bi = d["bias"] == 1
    so, sp = d["score_own"][bi].astype(float), d["score_paired"][bi].astype(float)
    auc = "native|auroc_0.25"
    return float(df[auc].mean()), float(np.ravel(assoc)[0]), float((so - sp).mean() / sp.std())


def upsample(m):
    """Latent grid (22, 27, 20) to the raw voxel grid: factor 8 (the VAE padding is at the end of each axis)."""
    return ndimage.zoom(np.asarray(m, np.float32), 8, order=1, grid_mode=True, mode="grid-constant")[:173, :211, :155]


def mean_map(path):
    """Mean |map| over the conflicting bias subjects (each map brain-masked and summed to 1) and mean bias support E."""
    import make_all_figures as M
    import xai_metrics as X
    m, e = M._mean_abs_map(path, X._BR["brain"].reshape(-1, 22, 27, 20), X.BRAIN_ROW)
    return upsample(m), upsample(e)


def fig_audit():
    biased, control = six_seed_paths()
    (mb, e), (mc, _) = mean_map(biased[0]), mean_map(control[0])
    vol = volume("near")
    cy = int(round(np.average(np.arange(e.shape[1]), weights=(e ** 2).sum((0, 2)))))
    cx = int(round(np.average(np.arange(e.shape[0]), weights=(e ** 2).sum((1, 2)))))
    cz = int(round(np.average(np.arange(e.shape[2]), weights=(e ** 2).sum((0, 1)))))
    cut = lambda a: np.rot90(a[:, cy, :])
    base, E, A, B = cut(vol), cut(e), cut(mb), cut(mc)
    inside = base > 0
    A, B, E = np.where(inside, A, 0), np.where(inside, B, 0), np.where(inside, E, 0)
    vmax = np.percentile(np.concatenate([A[inside], B[inside]]), 99.5)

    fig = plt.figure(figsize=(W, 3.75))
    g = fig.add_gridspec(2, 3, height_ratios=[1.3, 1], wspace=0.03, hspace=0.04, left=0.0, right=0.655, top=0.86, bottom=0.135)
    col, row = cx, 154 - cz
    box = (col - 32, col + 32, row + 26, row - 26)
    heads = ["Where the\nshortcut is", "Map: model with\nthe shortcut", "Map: model that\nnever saw it"]
    for j, head in enumerate(heads):
        for i in range(2):
            ax = fig.add_subplot(g[i, j])
            brain(ax, base)
            data, vm = ((E, E.max()) if j == 0 else (A if j == 1 else B, vmax))
            ax.imshow(data, cmap="viridis" if j == 0 else "inferno", vmin=0, vmax=vm,
                      alpha=np.clip(data / (0.45 * vm), 0, 0.92), interpolation="bilinear")
            if j:
                ax.contour(E, levels=[0.25 * E.max()], colors="#00E5FF", linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(i == 1); sp.set_color("#E69F00"); sp.set_linewidth(2)
            if i == 0:
                ax.set_title(head, pad=3, fontsize=8.5)
                ax.set_xlim(12, 161); ax.set_ylim(150, 12)
                ax.add_patch(plt.Rectangle((box[0], box[3]), box[1] - box[0], box[2] - box[3], fill=False, ec="#E69F00", lw=1))
                if j == 0:
                    ax.text(16, 22, "R", color="white", fontsize=8, va="top")
            else:
                ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    cax = fig.add_axes([0.245, 0.04, 0.2, 0.025])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="inferno"), cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["low", "high"], fontsize=7); cb.ax.tick_params(length=0, pad=1); cb.outline.set_linewidth(0.5)
    fig.text(0.238, 0.028, "attribution\n(one scale)", ha="right", va="bottom", fontsize=7)
    fig.text(0.455, 0.028, "cyan: shortcut\noutline", ha="left", va="bottom", fontsize=7, color="#007C8A")

    stats = [np.array([seed_stats(p) for p in group]) for group in (biased, control)]
    for s in stats:
        print(np.round(s.mean(0), 3), np.round(s.min(0), 3), np.round(s.max(0), 3))
    panels = [("Finds the region (AUROC)", "overlap", (0.5, 1.04), [0.5, 0.75, 1.0]),
              ("Tracks reliance (partial ρ)", "overlap", (0.0, 0.85), [0, 0.4, 0.8]),
              ("Twin shift (SD)", "separates", (0.0, 0.33), [0, 0.1, 0.2, 0.3])]
    g2 = fig.add_gridspec(3, 1, left=0.73, right=0.995, top=0.91, bottom=0.11, hspace=0.62)
    rng = np.random.default_rng(0)
    for k, (title, verdict, ylim, ticks) in enumerate(panels):
        ax = fig.add_subplot(g2[k])
        for x, (s, c) in enumerate(zip(stats, (BLUE, GREY))):
            v = s[:, k]
            ax.hlines(v.mean(), x - 0.28, x + 0.28, color=c, lw=2)
            ax.scatter(x + rng.uniform(-0.16, 0.16, len(v)), v, s=13, color=c, edgecolor="white", linewidth=0.35, zorder=4)
        ax.set_xlim(-0.55, 1.55); ax.set_ylim(*ylim); ax.set_yticks(ticks)
        ax.set_xticks([0, 1], ["with", "never saw"] if k == 2 else ["", ""], fontsize=8)
        ax.tick_params(axis="x", length=0); ax.grid(axis="x", visible=False); ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, pad=3, fontsize=8.5)
        ax.text(0.5, 0.06, verdict, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                color="#B00020" if verdict == "overlap" else "#00704A")
    fig.text(0.005, 0.985, "a", fontsize=11, fontweight="bold", va="top")
    fig.text(0.672, 0.985, "b", fontsize=11, fontweight="bold", va="top")
    save(fig, "h2_audit")


def fig_design():
    biased, _ = six_seed_paths()
    z = np.load(biased[0], allow_pickle=True)
    i = [str(n).split("/")[-1] for n in z["names"]].index(SUBJECT)
    e = upsample(z["bias_energy"][i])
    own, twin = coronal(volume("near")), coronal(volume("no"))
    E = np.where(own > 0, coronal(e), 0)

    H = 2.65
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def thumb(x, y, img, title, color):
        h = 1.04; w = h * img.shape[1] / img.shape[0]
        a = fig.add_axes([x / W, y / H, w / W, h / H])
        brain(a, img); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color(color); sp.set_linewidth(2)
        ax.text(x + w / 2, y + h + 0.05, title, ha="center", va="bottom", fontsize=8, fontweight="bold", color=color)
        return a, w

    _, w = thumb(1.62, 1.36, own, "image with the bias", ORANGE)
    thumb(1.62, 0.06, twin, "same subject without it", BLUE)
    a, _ = thumb(0.04, 0.71, own, "bias support $E$", "#8a6d00")
    a.imshow(E, cmap="viridis", vmin=0, vmax=E.max(), alpha=np.clip(E / (0.45 * E.max()), 0, 0.95), interpolation="bilinear")
    ax.text(0.04 + w / 2, 0.64, "squared difference of\nthe two latents", ha="center", va="top", fontsize=7)

    def box(x, y, bw, bh, txt, fc, ec, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.07", fc=fc, ec=ec, lw=1.1))
        ax.text(x + bw / 2, y + bh / 2, txt, ha="center", va="center", fontsize=fs)

    def arrow(p0, p1):
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", lw=1, color="#444444", shrinkA=1, shrinkB=1))

    r = 1.62 + w
    arrow((1.6, 1.82), (0.04 + w + 0.03, 1.4))
    arrow((1.6, 0.62), (0.04 + w + 0.03, 1.06))
    box(3.22, 0.3, 0.86, 1.92, "one trained\nclassifier\n\n(CNN or\ndiffusion)", "#f2f2f2", "#555555")
    arrow((r + 0.02, 1.88), (3.2, 1.88)); arrow((r + 0.02, 0.58), (3.2, 0.58))
    box(4.34, 1.66, 0.86, 0.44, "margin\n$m$(own)", "#fdeee3", ORANGE)
    box(4.34, 0.36, 0.86, 0.44, "margin\n$m$(twin)", "#e6f1fa", BLUE)
    arrow((4.09, 1.88), (4.33, 1.88)); arrow((4.09, 0.58), (4.33, 0.58))
    box(5.46, 0.64, 1.5, 1.18, "", "#eef8ee", "#2e7d32")
    ax.text(6.21, 1.68, "twin shift", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1b5e20")
    ax.text(6.21, 1.29, r"$\frac{\mathrm{mean}\;[\,m(\mathrm{own}) - m(\mathrm{twin})\,]}{\mathrm{SD}\;[\,m(\mathrm{twin})\,]}$",
            ha="center", va="center", fontsize=10)
    ax.text(6.21, 0.86, "over subjects\nwith the bias", ha="center", va="center", fontsize=7)
    arrow((5.21, 1.88), (5.6, 1.83)); arrow((5.21, 0.58), (5.6, 0.63))
    save(fig, "f1_design")


if __name__ == "__main__":
    fig_hero()
    fig_audit()
    fig_design()
