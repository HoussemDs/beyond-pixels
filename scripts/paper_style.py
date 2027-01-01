"""Single style module for every paper figure. Import first, before pyplot figures are made.
Palette (Okabe-Ito, colour-blind safe), one colour per model family and per CNN arm, used identically in every figure:
  diffusion = blue, CNN = vermillion, DFR head = green, matched no-bias control = grey, did-not-learn = reddish purple.
Sizes: base 8 pt at final width (wide 7.0 in, narrow 3.4 in). Outputs: SVG (Typst), vector PDF (LaTeX), 300 dpi PNG."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "paper_fig"
BLUE, ORANGE, GREY, SKY, RED, GREEN, YELLOW = "#0072B2", "#D55E00", "#6b6b6b", "#56B4E9", "#CC79A7", "#009E73", "#E69F00"
FAM = {"diffusion": BLUE, "cnn": ORANGE, "dfr": GREEN, "control": GREY, "failed": RED}
LIGHT = {"diffusion": SKY, "cnn": "#F0A070", "dfr": "#66C9A9"}  # lighter tint of the same hue (secondary series)
PHI_TICKS = [0.43, 0.80, 0.95]
W, N = 7.0, 3.4
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 9,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5, "grid.color": "#888888",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
    "svg.fonttype": "path", "pdf.fonttype": 42, "image.interpolation": "nearest",
    "figure.dpi": 100, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "figure.constrained_layout.use": False})


def save(fig, name, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    (out / "pdf").mkdir(exist_ok=True)
    (out / "png").mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.svg")
    fig.savefig(out / "pdf" / f"{name}.pdf")
    fig.savefig(out / "png" / f"{name}.png", dpi=300)
    plt.close(fig)
    print("ok", name)


def panel(ax, letter, x=-0.01, y=1.14):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def ci_t(x):
    """95% t-interval half-width of the mean over seeds (n>=2), else nan."""
    import numpy as np
    from scipy import stats
    x = np.asarray(x, float)
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
