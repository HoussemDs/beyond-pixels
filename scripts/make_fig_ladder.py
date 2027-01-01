"""Label-budget ladder figure (3 Dec, small: reads one saved CSV). Run: .venv/bin/python scripts/make_fig_ladder.py
Gap by bias-group label budget, CNN and diffusion, two-level 95% intervals, from the CPU kernel beyond-pixels-ladder."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_style as PS  # noqa: E402
from paper_style import BLUE, ORANGE, W, panel  # noqa: E402

r = pd.read_csv(ROOT / "outputs/kaggle/account-b/ladder_v14/ladder/ladder_results.csv")
c = r[(r.section == "cell") & (r.metric == "gap")]
CELLS = [("near_bias", "r0.95", "near, φ 0.95"), ("near_bias", "r0.80", "near, φ 0.80"),
         ("near_bias", "full", "near, full split"), ("far_bias", "full", "far, full split")]
XL = ["P", "U", "R", "B"]
SERIES = [  # family, offset, marker, colour, filled, label, level per x position
    ("cnn", -0.18, "o", ORANGE, True, "CNN (refit: 512 features)", ["plain", "refit_unbalanced", "refit", "balanced"]),
    ("diffusion", 0.06, "s", BLUE, True, "Diffusion (refit: 512 features)", ["plain", "refit1b_unbalanced", "refit1b", "balanced"]),
    ("diffusion", 0.22, "s", BLUE, False, "Diffusion (refit: 64 features)", [None, "refit1a_unbalanced", "refit1a", None]),
]

fig, axs = plt.subplots(1, 4, figsize=(W, 2.7), sharey=True)
for ax, (sc, sub, title), ltr in zip(axs, CELLS, "abcd"):
    for fam, off, mk, col, filled, lab, levels in SERIES:
        for i, lv in enumerate(levels):
            q = c[(c.family == fam) & (c.level == lv) & (c.scenario == sc) & (c.subset == sub)]
            if q.empty:
                continue
            q = q.iloc[0]
            ax.errorbar(i + off, q.point, yerr=[[max(q.point - q.lo, 0)], [max(q.hi - q.point, 0)]], fmt=mk, ms=4, color=col,
                        mfc=col if filled else "white", lw=.8, capsize=1.5, label=lab if (ltr == "a" and i == 1) else None)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(XL, fontsize=8); ax.set_xlim(-0.5, 3.5)
    ax.set_title(title, fontsize=8); panel(ax, ltr); ax.grid(axis="x", alpha=0)
axs[0].set_ylabel("Gap (points)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=7)
fig.text(0.5, 0.075, "P: plain    U: refit, unbalanced    R: refit, group labels    B: balanced training", ha="center", fontsize=7.5)
fig.tight_layout(rect=(0, 0.12, 1, 1))
PS.save(fig, "f14_ladder")
