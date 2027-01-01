"""F5 (plan v10): specification curve of the explanation-vs-reliance association. CPU, minutes. Every declared pipeline is shown, including those where the
claim fails (Steegen et al. 2016 style; the choice list is fixed here, before looking at the curve):
  metric in {AUROC, mass, signed mass} x bias-support threshold q in {0.1, 0.25, 0.5} x covariates in {E, E+label+S+D} x method in {rank partial (Spearman), linear partial (Pearson)},
  per run (diffusion native, CNN IG; 2 seeds each, full and r0.95) on the bias subjects. Output: outputs/analysis/xai_cpu/multiverse/{spec.csv,summary.md} and
  docs/draft_fig/v10/f9_multiverse.png. No p-values, estimates only (2 seeds). Tests: tests/test_multiverse.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "multiverse"
FIG = ROOT / "docs" / "draft_fig" / "v10"
METHOD = {"diffusion": "native", "cnn": "ig"}
KINDS = ("auroc", "mass", "signedmass")
QS = (0.1, 0.25, 0.5)
COVS = {"E": ["E"], "E+label+S+D": ["E", "label", "S", "D"]}


def partial_linear(x, y, Z):
    A = np.c_[np.ones(len(x)), Z]
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else np.nan


def main():
    import xai_report as XR
    import xai_report_v10 as R
    rows = []
    for f in sorted((ROOT / "outputs" / "analysis" / "xai").glob("*_per_subject.csv")):
        nm = f.name.replace("_per_subject.csv", "")
        if "legacy" in nm:
            continue
        fam, tag = nm.split("_", 1)
        d = pd.read_csv(f)
        d["E"] = d["name"].map(XR.energy(fam, tag))
        sd = np.array([R.parse_name(n) for n in d["name"]]); d["S"], d["D"] = sd[:, 0], sd[:, 1]
        y = d["R"].to_numpy(float)
        for kind in KINDS:
            for q in QS:
                col = f"{METHOD[fam]}|{kind}_{q}"
                x = d[col].to_numpy(float)
                for cn, cols in COVS.items():
                    ok = np.isfinite(x)
                    Z = d.loc[ok, cols].to_numpy(float)
                    rows.append({"run": nm, "family": fam, "cell": tag.rsplit("_s", 1)[0], "seed": tag.rsplit("_s", 1)[1], "metric": kind, "q": q, "covariates": cn,
                                 "method": "rank", "rho": R.partial_multi(x[ok], y[ok], Z)})
                    rows.append({"run": nm, "family": fam, "cell": tag.rsplit("_s", 1)[0], "seed": tag.rsplit("_s", 1)[1], "metric": kind, "q": q, "covariates": cn,
                                 "method": "linear", "rho": partial_linear(x[ok], y[ok], Z)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(OUT / "spec.csv", index=False)
    g = df.groupby(["family", "cell", "covariates"]).rho.agg(["count", "min", "median", "max"]).round(2)
    frac = df.groupby(["family", "cell", "covariates"]).rho.apply(lambda s: float((s > 0.2).mean())).round(2).rename("share_rho_gt_0.2")
    (OUT / "summary.md").write_text("# Specification curve (all declared pipelines)\n\n```\n" + g.join(frac).to_string() + "\n```\n")
    print(g.join(frac).to_string())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True)
    col = {"diffusion": "#0072B2", "cnn": "#D55E00"}
    for i, cell in enumerate(("full", "r095_d0")):
        for j, cn in enumerate(COVS):
            ax = axes[i, j]
            for fam in ("diffusion", "cnn"):
                s = df[(df.family == fam) & (df.cell.str.endswith(cell)) & (df.covariates == cn)].sort_values("rho").reset_index(drop=True)
                ax.scatter(np.arange(len(s)) + (0.0 if fam == "diffusion" else 0.0), s.rho, s=9, color=col[fam], alpha=.6, label=fam)
            ax.axhline(0, color="k", lw=.6); ax.set_title(f"{cell}, covariates {cn}", fontsize=8); ax.grid(alpha=.25, lw=.5)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=7); axes[0, 0].set_ylabel("partial correlation with reliance"); axes[1, 0].set_ylabel("partial correlation with reliance")
    fig.suptitle("Specification curve: every declared pipeline (3 metrics x 3 thresholds x rank/linear x 2 seeds), sorted; 2 seeds, estimates only", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "f9_multiverse.png", dpi=170)


if __name__ == "__main__":
    main()
