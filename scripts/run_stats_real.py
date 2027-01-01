"""Real-data run of the pre-declared cross-cell statistics (analysis-plan 7b items 2 to 4), CPU only.
Reads usable rows of outputs/manifest.csv, near_bias cells that BOTH families have (full phi 0.43, r0.80 phi 0.80, r0.95 phi 0.95,
draw 0), seeds averaged within subject. Families: diffusion = final EMA step 20000 rows (a declared choice: the S1-primary matched-val checkpoint exists only for r0.95 d0, so one rule for all cells; bootstrap_summary.md prefers the selected rule where it exists, so numbers can differ slightly), CNN = protocol v2 base. Writes
outputs/analysis/stats_real.md. With 3 cells (3 correlation levels) the cell-level models have very few degrees of freedom:
the output is DESCRIPTIVE and says so. Usage: .venv/bin/python scripts/run_stats_real.py [--boot 2000]"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
from src.stats.bayesian import bayesian_gap_model  # noqa: E402
from src.stats.bootstrap import family_gap_gee, holm_adjust, random_intercept_model  # noqa: E402
from src.stats.paired_bootstrap import describe, from_manifest, load_truth  # noqa: E402
from src.stats.phase_diagram import dose_response_slopes  # noqa: E402

def md(df, index=True):
    d = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False))


CORR = {"full": 0.43, "r0.80": 0.80, "r0.95": 0.95}

ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
fn, y, b, D = load_truth("data/simba_jamia2024/test.csv")
ents = [describe(e, y, b, fn) for e in from_manifest("outputs/manifest.csv", "outputs/kaggle")]
rows, gaps = [], {}
for fam, var in (("diffusion", "final"), ("cnn", "v2")):
    for sub, corr in CORR.items():
        es = [e for e in ents if e["family"] == fam and e["variant"] == var and e["scenario"] == "near_bias"
              and e["subset"] == sub and e["draw"] == 0]
        if not es:
            continue
        c = np.mean([e["correct"] for e in es], axis=0)
        n_seed = len({e["train_seed"] for e in es})
        al = y == b
        gaps[(fam, sub)] = (c[al].mean() - c[~al].mean(), n_seed)
        for i in range(len(y)):
            rows.append({"subject_id": f"{i:05d}", "cell_id": f"phi{corr}", "family": fam, "correlation": corr,
                         "correct": c[i], "split": "test_aligned" if al[i] else "test_conflicting"})
df = pd.DataFrame(rows)
out = ["# Cross-cell statistics on real data (17 Nov, CPU, descriptive: 3 cells)\n",
       "Cells: near_bias phi 0.43 (full), 0.80, 0.95, draw 0. Diffusion = final EMA step 20000 (one rule for all three cells; the matched-val selected checkpoint exists only for r0.95 d0); CNN = v2 base. Seeds averaged within subject; subject = resampling unit.\n",
       "## Per-cell gaps (aligned minus conflicting, points)\n", "| cell | diffusion (n seeds) | CNN v2 base (n seeds) | CNN minus diffusion |", "|---|---|---|---|"]
cells = [s for s in CORR if ("diffusion", s) in gaps and ("cnn", s) in gaps]
for s in cells:
    gd, nd = gaps[("diffusion", s)]
    gc, nc = gaps[("cnn", s)]
    out.append(f"| {s} (phi {CORR[s]}) | {100 * gd:+.1f} ({nd}) | {100 * gc:+.1f} ({nc}) | {100 * (gc - gd):+.1f} |")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    dr = dose_response_slopes(df, n_boot=a.boot)
    gee = family_gap_gee(df)
    try:
        mm = random_intercept_model(df)
    except Exception as ex:  # a handful of cells can make the mixed model singular
        mm = None
        mm_err = str(ex)
out.append("\n## Dose-response (logistic slope of correctness on phi among conflicting subjects; more negative = faster penalty growth)\n")
out.append(f"Slopes per unit phi: diffusion {dr['slopes']['diffusion']:+.2f}, CNN {dr['slopes']['cnn']:+.2f}; difference (diffusion minus CNN) "
           f"{dr['diff_diffusion_minus_cnn']:+.2f} [{dr['ci_low']:+.2f}, {dr['ci_high']:+.2f}] (subject-cluster bootstrap, {dr['n_boot_used']} resamples). "
           "A positive difference means the diffusion penalty grows more slowly than the CNN's.\n")
out.append("## GEE (linear probability, subject-clustered SEs): correct ~ conflict * diffusion * correlation\n")
t = pd.DataFrame({"coef": gee.params, "se": gee.bse, "p": gee.pvalues})
t["p_holm_over_interactions"] = np.nan
inter = [k for k in t.index if "conflict" in k and "diffusion" in k]
t.loc[inter, "p_holm_over_interactions"] = holm_adjust(t.loc[inter, "p"].to_numpy())
out.append(md(t.round(4)) + "\n")
out.append("Key term (the plan's family by correlation): `conflict:diffusion:correlation`. Negative conflict coefficient = lower accuracy on conflicting subjects; the diffusion interaction says how much of that penalty diffusion avoids.\n")
if mm is not None:
    out.append("## Mixed model with random intercept per cell (3 cells: descriptive only)\n")
    out.append(str(mm.summary().tables[1]) + "\n")
else:
    out.append(f"## Mixed model: not estimable with 3 cells ({mm_err}). Use the GEE.\n")
gd = [gaps[("diffusion", s)][0] for s in cells]
gc = [gaps[("cnn", s)][0] for s in cells]
res = bayesian_gap_model(gd, gc, rope=0.02, prior_sd=0.1, paired=True)  # one entry per cell, same cell order
out.append("## Bayesian twin on the per-cell paired difference (diffusion minus CNN), 3 cells, df 2: very wide, descriptive\n")
out.append(md(pd.DataFrame([res["primary"]]).round(4), index=False) + "\n")
out.append("Sensitivity over prior scales:\n\n" + md(res["sensitivity"].round(4), index=False) + "\n")
open("outputs/analysis/stats_real.md", "w").write("\n".join(out))
print("\n".join(out))
