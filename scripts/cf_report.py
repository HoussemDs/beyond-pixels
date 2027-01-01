"""RQ4 report (plan v10, R4): reads <out>/cf_rows.csv of the counterfactual jobs (outputs/kaggle/*/xai-g3*/outputs/xai_cf_*/cf_rows.csv) and writes
outputs/analysis/xai_cpu/cf/{cf_table.csv,cf_paired.csv,summary.md}. For every model the FULL declared grid (generator x t0 x cfg), mean with a subject bootstrap 95 percent
interval (2000 draws) of: eff_D (1 = a full disease step towards the target class), bias_change (0 ideal), tea_effectiveness, tea_amplification, validity, edit norm ratio.
Paired differences biased minus matched control over the same subjects (same fixed subject draw), headline cell t0 0.5 / cfg 3 marked. No cell is selected; the minimum
detectable effect is reported as 1.96 x the median subject SD / sqrt(n) of eff_D. Tests: tests/test_cf_report.py."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "cf"
METRICS = ["eff_D", "bias_change", "tea_effectiveness", "tea_amplification", "valid", "edit_norm_ratio"]
PAIRS = [("cf_r095_d0_s0", "cf_ctrl_n740_d0_s0"), ("cf_full_s0", "cf_ctrl_full_s0")]


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mde(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def table(df):
    rows = []
    for (model, gen, t0, cfg), g in df.groupby(["model", "gen", "t0", "cfg"]):
        r = {"model": model, "gen": gen, "t0": t0, "cfg": cfg, "n": len(g), "headline": bool(t0 == 0.5 and cfg == 3.0)}
        for m in METRICS:
            e, lo, hi = boot_ci(g[m])
            r[m], r[m + "_lo"], r[m + "_hi"] = e, lo, hi
        r["eff_D_mde95"] = mde(g["eff_D"])
        rows.append(r)
    return pd.DataFrame(rows)


def paired(df, a, b):
    rows = []
    A, Bm = df[df.model == a], df[df.model == b]
    for (gen, t0, cfg), g in A.groupby(["gen", "t0", "cfg"]):
        h = Bm[(Bm.gen == gen) & (Bm.t0 == t0) & (Bm.cfg == cfg)]
        m = g.merge(h, on="subject", suffixes=("_b", "_c"))
        r = {"biased": a, "control": b, "gen": gen, "t0": t0, "cfg": cfg, "n_common": len(m), "headline": bool(t0 == 0.5 and cfg == 3.0)}
        for k in ("eff_D", "bias_change", "tea_amplification", "valid"):
            e, lo, hi = boot_ci(m[k + "_b"] - m[k + "_c"])
            r[k + "_diff"], r[k + "_lo"], r[k + "_hi"] = e, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for f in sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai-g3*" / "outputs" / "xai_cf_*" / "cf_rows.csv"))):
        d = pd.read_csv(f); d["model"] = "cf_" + Path(f).parent.name.replace("xai_cf_", ""); parts.append(d)
    if not parts:
        print("no counterfactual outputs yet"); return
    df = pd.concat(parts)
    t = table(df); t.round(4).to_csv(OUT / "cf_table.csv", index=False)
    p = pd.concat([paired(df, a, b) for a, b in PAIRS if a in set(df.model) and b in set(df.model)])
    p.round(4).to_csv(OUT / "cf_paired.csv", index=False)
    head = t[t.headline][["model", "gen", "n", "eff_D", "eff_D_lo", "eff_D_hi", "bias_change", "bias_change_lo", "bias_change_hi", "valid", "tea_effectiveness", "tea_amplification", "eff_D_mde95"]]
    (OUT / "summary.md").write_text("# RQ4 latent counterfactuals, headline cell t0 0.5, cfg 3 (full grid in cf_table.csv)\n\n```\n" + head.round(3).to_string(index=False)
                                    + "\n\nPaired biased minus control (headline):\n" + p[p.headline].round(3).to_string(index=False) + "\n```\n")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
