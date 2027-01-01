"""New paper figures for the 21-22 Nov results (CPU, seconds, saved CSVs only). Run: .venv/bin/python scripts/make_figs_22nov.py
Reads outputs/analysis/{dfr,cnn_arms,diff_seeds,two_level}. Writes docs/paper_fig/*.svg and docs/paper_fig/pdf/*.pdf (same convention as
make_paper_figures.py, which this imports for style) and PNG copies in docs/paper_fig/png/.
  f9_dfr            DFR head vs plain CNN vs unbalanced refit vs diffusion, gap and twin shift, four splits
  f10_cnn_arm_seeds per-seed gap of each CNN arm at phi 0.95 (bimodality / escape pattern) and base by draw
  f11_seeds_cnn_diff per-seed gaps CNN vs diffusion at near and far, all seeds
  f12_two_level     CNN minus diffusion gap with subject-only and two-level intervals (22 Nov two-level-all2)"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_style as PS  # noqa: E402  (single style)
import make_paper_figures as P  # noqa: E402
from paper_style import BLUE, ORANGE, GREY, SKY, RED, W, N, panel  # noqa: E402

AN = ROOT / "outputs" / "analysis"
GREEN = PS.GREEN


def save2(fig, name):
    PS.save(fig, name)


save = save2


# ------------------------------------------------------------------ f9 DFR
def fig_dfr():
    c = pd.read_csv(AN / "dfr" / "dfr_cells.csv")
    splits = ["near full", "near r0.80", "near r0.95", "far full"]
    xl = ["near, full\nφ 0.43\nn = 6", "near\nφ 0.80\nn = 6", "near\nφ 0.95\nn = 8", "far\nfull split\nn = 6"]
    heads = [("orig", "CNN, plain head", ORANGE), ("refit_unbalanced", "CNN, refit without balancing", PS.LIGHT["cnn"]), ("dfr", "CNN, DFR (group-balanced refit)", GREEN), ("diffusion", "Diffusion (no group labels)", BLUE)]
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.1))
    w = 0.2
    for ax, metric, yl, ltr in ((axs[0], "gap", "Gap (points)", "a"), (axs[1], "twin_shift_sd", "Twin shift (SD of twin margins)", "b")):
        for j, (h, lab, col) in enumerate(heads):
            r = c[(c["head"] == h) & (c.metric == metric)].set_index("split").reindex(splits)
            x = np.arange(4) + (j - 1.5) * w
            ax.bar(x, r.point, w * 0.9, color=col, label=lab if ltr == "a" else None, zorder=2)
            ax.errorbar(x, r.point, yerr=[(r.point - r.two_lo).clip(lower=0), (r.two_hi - r.point).clip(lower=0)], fmt="none", ecolor="k", lw=.8, capsize=1.5, zorder=3)
        ax.axhline(0, color="k", lw=.6); ax.set_xticks(range(4)); ax.set_xticklabels(xl); ax.set_ylabel(yl); panel(ax, ltr)
        ax.grid(axis="x", alpha=0)
    axs[0].set_xlabel("Split; n = CNN checkpoints", fontsize=8)
    axs[1].set_xlabel("Split; n = CNN checkpoints", fontsize=8)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save2(fig, "f9_dfr")

# ------------------------------------------------------------------ f13 DFR on the regularised arms
def fig_dfr_arms():
    d = pd.read_csv(ROOT / "outputs/kaggle/account-b/dfr-arms/dfr/dfr_results.csv")
    d = d[d.image_set == "own"].drop_duplicates(["model", "head"])
    arms = [("augdrop", "augmentation + dropout"), ("augstab", "augmentation + stab"), ("stabbn", "stab"), ("dropstab", "dropout + stab"), ("dropout", "dropout")]
    heads = [("orig", "plain head", ORANGE), ("refit_unbalanced", "refit without balancing", PS.LIGHT["cnn"]), ("dfr", "DFR (group-balanced refit)", GREEN)]
    fig, ax = plt.subplots(figsize=(W, 3.1)); w = 0.26
    for j, (h, lab, col) in enumerate(heads):
        for i, (a, _) in enumerate(arms):
            g = d[(d.arm == a) & (d["head"] == h)].gap_aligned_minus_conflicting * 100
            x = i + (j - 1) * w
            ax.bar(x, g.mean(), w * 0.9, color=col, label=lab if i == 0 else None, zorder=2)
            ax.scatter(np.full(len(g), x), g, s=9, color="k", zorder=3)
    ax.axhline(0, color="k", lw=.6); ax.set_xticks(range(len(arms)))
    nl = "\n"
    ax.set_xticklabels([l.replace(" + ", " +" + nl) + nl + "n = " + str(d[(d.arm == a) & (d["head"] == "dfr")].shape[0]) for a, l in arms])
    ax.set_ylabel("Gap (points), own images"); ax.grid(axis="x", alpha=0)
    ax.set_xlabel("Regularisation arm at φ = 0.95, draw 0 (n = seeds)", fontsize=8)
    ax.set_ylim(top=118); ax.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(); save2(fig, "f13_dfr_arms")


# ------------------------------------------------------------------ f10 CNN arms per seed
def fig_arm_seeds():
    d = pd.read_csv(AN / "cnn_arms" / "cnn_arms_per_seed.csv")
    d = d[~d.arm.str.contains("stale")]
    n = d[(d.scenario == "near_bias")]
    r95 = n[n.subset == "r0.95"]
    base_all = r95[r95.arm == "base"]
    arms = [("base", "base (d0)"), ("dropout", "dropout"), ("aug", "augmentation"), ("stab", "stab"), ("dropstab", "dropout + stab"),
            ("augstab", "augmentation + stab"), ("augdrop", "augmentation + dropout"), ("all", "all three")]
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    lo, hi = base_all.gap_pts.min(), base_all.gap_pts.max()
    ax.axvspan(lo, hi, color=GREY, alpha=.15, lw=0, label=f"range of 8 base runs ({lo:.0f} to {hi:.0f})")
    ax.axvline(24.76, color=BLUE, lw=1.1, ls="--", label="diffusion mean (+24.8, 3 draws)")
    ax.axvline(7.12, color=GREEN, lw=1.1, ls=":", label="DFR head, CNN base (+7.1, 8 ckpts)")
    for i, (a, lab) in enumerate(arms):
        s = r95[(r95.arm == a) & (r95.draw == 0)].sort_values("seed")
        y = i + np.linspace(-.18, .18, len(s)) if len(s) > 1 else np.array([float(i)])
        coll = (s.acc < 60).values
        esc = ((s.gap_pts < 20) & (s.acc >= 80)).values
        ok = ~coll & ~esc
        ax.scatter(s.gap_pts[ok], y[ok], s=26, color=ORANGE, zorder=3)
        ax.scatter(s.gap_pts[esc], y[esc], s=34, facecolor="white", edgecolor=ORANGE, lw=1.4, zorder=4)
        ax.scatter(s.gap_pts[coll], y[coll], s=34, marker="x", color=RED, lw=1.4, zorder=4)
        ax.plot([s.gap_pts.mean()] * 2, [i - .33, i + .33], color="k", lw=1.3, zorder=2)
    ax.set_yticks(range(len(arms))); ax.set_yticklabels([f"{l}  (n = {len(r95[(r95.arm == a) & (r95.draw == 0)])})" for a, l in arms])
    ax.invert_yaxis(); ax.axvline(0, color="k", lw=.6)
    ax.scatter([], [], s=26, color=ORANGE, label="seed"); ax.scatter([], [], s=34, facecolor="white", edgecolor=ORANGE, lw=1.4, label="escape (gap < 20, acc ≥ 80)")
    ax.scatter([], [], marker="x", color=RED, label="did not learn (acc < 60)"); ax.plot([], [], color="k", lw=1.3, label="arm mean")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2)
    ax.set_xlabel("Gap at φ 0.95, near location (points)"); ax.set_xlim(-8, 105); panel(ax, "a")
    # b: base by draw
    ax = axs[1]
    pos, labs = [], []
    for k, (sub, col) in enumerate((("r0.80", "φ 0.80"), ("r0.95", "φ 0.95"))):
        b = n[(n.subset == sub) & (n.arm == "base")]
        for dr in (0, 1, 2):
            s = b[b.draw == dr]
            x = k * 4 + dr
            ax.scatter(np.full(len(s), x) + np.linspace(-.12, .12, len(s)) if len(s) > 1 else [x], s.gap_pts, s=22, color=ORANGE, zorder=3)
            ax.plot([x - .3, x + .3], [s.gap_pts.mean()] * 2, color="k", lw=1.3, zorder=2)
            pos.append(x); labs.append(f"d{dr}\n({len(s)})")
    ax.set_xticks(pos); ax.set_xticklabels(labs, fontsize=7.5); ax.set_ylabel("Gap (points)")
    ax.text(1, 5, "φ 0.80", ha="center", fontsize=7); ax.text(5, 5, "φ 0.95", ha="center", fontsize=7)
    ax.set_ylim(0, 105); ax.set_xlabel("Training draw (base CNN; seeds)"); panel(ax, "b")
    fig.tight_layout(w_pad=2.5); save2(fig, "f10_cnn_arm_seeds")


# ------------------------------------------------------------------ f11 seeds CNN vs diffusion
def fig_seeds():
    """f11: (a) per-seed gaps, near and far; (b) two-level vs subject-only intervals of CNN minus diffusion."""
    r = pd.read_csv(AN / "diff_seeds" / "per_run.csv")
    pl = pd.read_csv(AN / "diff_seeds" / "pooled.csv").set_index(["cell", "family"])
    r["gap_pts"] = r.gap * 100
    t = pd.read_csv(AN / "two_level" / "two_level_gap_twin.csv")
    t = t[(t.section == "cnn_minus_diffusion") & t.label.str.contains("all draws")].copy()
    t["split"] = t.label.str.split(":").str[0]
    t = t.set_index("split").loc[["full", "r0.80", "r0.95", "far"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.75))
    # a: seeds
    pos, labs, k = [], [], 0
    for cell, cl in (("near", "near"), ("far", "far")):
        for fam, col, lab in (("diffusion", BLUE, "Diffusion"), ("cnn", ORANGE, "CNN")):
            s = r[(r.family == fam) & (r.cell == cell)].sort_values("seed")
            m = pl.loc[(cell, fam)]
            xc = k * 1.4
            x = np.full(len(s), xc) + np.linspace(-.42, .42, len(s))
            a.scatter(x, s.gap_pts, s=26, color=col, zorder=3)
            for xi, (_, row) in zip(x, s.iterrows()):
                a.annotate(str(int(row.seed)), (xi, row.gap_pts), xytext=(0, 4.5), textcoords="offset points", fontsize=7, color="#444444", ha="center")
            a.errorbar([xc + .74], [m.mean_gap], yerr=[[m.mean_gap - m.t95_seed_lo], [m.t95_seed_hi - m.mean_gap]], fmt="s", color="k", ms=5.5, capsize=3, lw=1.1, zorder=4)
            a.text(xc, 0.02, f"n = {len(s)}\nSD {m.sd_seeds:.1f}", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5)
            pos.append(xc); labs.append(f"{lab}\n{cl}"); k += 1
        k += .5
    a.axhline(0, color="k", lw=.6); a.set_xticks(pos); a.set_xticklabels(labs, fontsize=7)
    a.set_xlim(-.6, pos[-1] + 1.05); a.set_ylim(-10, 38); a.set_ylabel("Gap at full split, φ 0.43 (points)")
    a.scatter([], [], s=26, color=GREY, label="one dot per seed (index above)")
    a.errorbar([], [], yerr=[[], []], fmt="s", color="k", ms=5.5, capsize=3, label="mean, 95% t-interval over seeds")
    a.legend(frameon=False, fontsize=7, loc="upper left"); panel(a, "a", y=1.04)
    # b: two-level vs subject-only
    b.axvspan(-3.3, 3.3, color=SKY, alpha=.3, lw=0, label="equivalence margin ±3.3")
    for i, (sp, q) in enumerate(t.iterrows()):
        b.errorbar([q.point], [i - .2], xerr=[[q.point - q.two_lo], [q.two_hi - q.point]], fmt="o", color=ORANGE, ms=5.5, capsize=3, lw=1.3, label="two-level 95%" if i == 0 else None)
        b.errorbar([q.point], [i + .2], xerr=[[q.point - q.sub_lo], [q.sub_hi - q.point]], fmt="D", mfc="white", mec="#555555", ms=4.5, ecolor="#555555", capsize=2.5, lw=1.3, label="subject-only 95%" if i == 0 else None)
    b.axvline(0, color="k", lw=.6); b.set_yticks(range(4))
    b.set_yticklabels(["near, φ 0.43\nCNN 6, diffusion 6", "near, φ 0.80\nCNN 8, diffusion 4", "near, φ 0.95\nCNN 8, diffusion 4", "far, φ 0.43\nCNN 6, diffusion 6"], fontsize=7)
    b.set_ylim(3.6, -0.7); b.set_xlabel("CNN minus diffusion gap (points)")
    b.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.02)); panel(b, "b", y=1.04)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.92)
    save2(fig, "f11_seeds_cnn_diff")


if __name__ == "__main__":
    for f in (fig_dfr, fig_dfr_arms, fig_arm_seeds, fig_seeds):
        f()
