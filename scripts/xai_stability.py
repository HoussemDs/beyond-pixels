"""T2 (plan v10, R11): repeatability of the saved XAI maps across training seeds, and within-family explainer agreement.
CPU, numpy, seconds. Brain blocks only, absolute maps, subjects common to both seeds. Per-subject distributions, no p-values
(2 seeds: estimates, not tests). Cross-FAMILY comparison is deliberately NOT made (different grids of origin, units, subject sets).
 - repeatability: per cell (full, r095_d0) and family, seed 0 vs seed 1 of the same method: per-subject Spearman and top-k Dice (k=64,128);
   split by aligned / conflicting; also on bias subjects only.
 - within-family agreement: CNN integrated gradients vs Grad-CAM (same model), diffusion native vs low-noise vs high-noise bands.
 - ties: fraction of distinct values among brain blocks (the CNN maps are sum-pooled from 8^3 blocks; heavy ties would distort Kendall tau).
Output: outputs/analysis/xai_cpu/stability/{per_subject.csv,summary.csv,summary.md}. Tests: tests/test_xai_stability.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "stability"
KS = (64, 128)


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else np.nan


def topk_dice(a, b, k):
    k = min(k, a.size)
    ta = set(np.argpartition(-a, k - 1)[:k].tolist())
    tb = set(np.argpartition(-b, k - 1)[:k].tolist())
    return 2 * len(ta & tb) / (2 * k)


def distinct_fraction(a):
    return float(len(np.unique(a)) / a.size)


def pair_table(bx, by, brain_all, brain_row, methods, label):
    """Per-subject agreement of maps of bundles bx and by (dict from xai_metrics) for each method in `methods` (name in bx, name in by)."""
    pos = {n: i for i, n in enumerate(by["names"])}
    rows = []
    for i, nm in enumerate(bx["names"]):
        j = pos.get(nm)
        if j is None:
            continue
        br = brain_all[brain_row[nm]].ravel()
        r = {"pair": label, "name": nm, "label": int(bx["labels"][i]), "aligned": int(bx["labels"][i] == 1), "bias": int(bx["bias"][i])}
        for mx, my in methods:
            a = np.abs(bx["methods"][mx][i])[br]
            b = np.abs(by["methods"][my][j])[br]
            r[f"{mx}~{my}|spearman"] = spearman(a, b)
            for k in KS:
                r[f"{mx}~{my}|dice{k}"] = topk_dice(a, b, k)
            r[f"{mx}|distinct"] = distinct_fraction(a)
        rows.append(r)
    return rows


def summarise(df):
    out = []
    for pair, g in df.groupby("pair"):
        cols = sorted({c.split("|")[0] for c in g.columns if "|spearman" in c})
        for c in cols:
            if g[f"{c}|spearman"].isna().all():
                continue
            for grp, sub in (("all", g), ("bias", g[g["bias"] == 1]), ("bias_conflicting", g[(g["bias"] == 1) & (g["aligned"] == 0)]),
                             ("bias_aligned", g[(g["bias"] == 1) & (g["aligned"] == 1)])):
                if len(sub) == 0:
                    continue
                s = sub[f"{c}|spearman"]
                out.append({"pair": pair, "methods": c, "group": grp, "n": len(sub), "spearman_median": s.median(), "spearman_q25": s.quantile(.25),
                            "spearman_q75": s.quantile(.75), "dice64_median": sub[f"{c}|dice64"].median(), "dice128_median": sub[f"{c}|dice128"].median()})
    return pd.DataFrame(out)


def main():
    import xai_metrics as X
    OUT.mkdir(parents=True, exist_ok=True)
    br_all, br_row = X._BR["brain"], X.BRAIN_ROW
    bundles = {f"{b['family']}_{b['tag']}": b for b in X.load_bundles(False)}
    rows = []
    for fam, ms in (("diffusion", [("native", "native")]), ("cnn", [("ig", "ig"), ("gradcam", "gradcam")])):
        for cell in ("full", "r095_d0"):
            a, b = bundles.get(f"{fam}_{'diff_' if fam == 'diffusion' else 'cnn_'}{cell}_s0"), bundles.get(f"{fam}_{'diff_' if fam == 'diffusion' else 'cnn_'}{cell}_s1")
            if a is None or b is None:
                print("missing", fam, cell); continue
            rows += pair_table(a, b, br_all, br_row, ms, f"{fam}|{cell}|seed0_vs_seed1")
    for name, bnd in bundles.items():
        if bnd["family"] == "cnn":
            rows += pair_table(bnd, bnd, br_all, br_row, [("ig", "gradcam")], f"cnn|{name}|ig_vs_gradcam")
        else:
            rows += pair_table(bnd, bnd, br_all, br_row, [("native", "native_low"), ("native", "native_high"), ("native_low", "native_high")], f"diffusion|{name}|bands")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_subject.csv", index=False)
    s = summarise(df)
    s.round(3).to_csv(OUT / "summary.csv", index=False)
    d = {c.split("|")[0]: float(df[c].median()) for c in df.columns if c.endswith("|distinct")}
    (OUT / "summary.md").write_text("# XAI map repeatability (seed 0 vs seed 1) and within-family agreement\n\n" + "```\n" + s.round(3).to_string(index=False) + "\n```"
                                    + "\n\nMedian fraction of distinct values per map (ties): " + str({k: round(v, 3) for k, v in d.items()}) + "\n")
    print(s[s["group"] == "bias"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
