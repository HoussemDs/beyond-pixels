"""F1 equivalence (plan v10, R7, R8): CNN v2 minus diffusion gap per cell, subject-level paired bootstrap (the same 499 test subjects), TOST at the margin
declared in docs/analysis-plan.md (3.3 points, from controls only) plus the equivalence curve (smallest margin at which the 90 percent interval is inside
+-margin). Seeds are averaged within subject (unit: test subject, conditional on the trained seeds; seed variance is NOT in this interval, stated).
Gap = aligned minus conflicting accuracy in points. 'Undecided' is never written as 'no difference'. Output outputs/analysis/xai_cpu/equivalence/{equivalence.csv,summary.md}.
Tests: tests/test_equivalence_full.py."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "equivalence"
MARGIN = 3.3


def gap_points(c, al):
    return 100 * (c[al].mean() - c[~al].mean())


def boot_diff(c_a, c_b, al, B=5000, seed=0):
    """Bootstrap subjects: returns (point estimate of gap_a - gap_b, array of bootstrap estimates)."""
    rng = np.random.default_rng(seed)
    n = len(al)
    est = gap_points(c_a, al) - gap_points(c_b, al)
    bs = np.empty(B)
    for i in range(B):
        k = rng.integers(0, n, n)
        bs[i] = gap_points(c_a[k], al[k]) - gap_points(c_b[k], al[k])
    return est, bs


def tost(bs, margin):
    """Equivalent iff the 90 percent percentile interval lies inside (-margin, margin)."""
    lo, hi = np.percentile(bs, [5, 95])
    return bool(lo > -margin and hi < margin), float(lo), float(hi)


def main():
    from src.stats.paired_bootstrap import describe, from_manifest, load_truth
    fn, y, b, D = load_truth("data/simba_jamia2024/test.csv")
    al = y == b
    ents = [describe(e, y, b, fn) for e in from_manifest("outputs/manifest.csv", "outputs/kaggle")]
    rows = []
    for scen, sub in (("near_bias", "full"), ("near_bias", "r0.80"), ("near_bias", "r0.95"), ("far_bias", "full")):
        sel = {}
        for fam, var in (("diffusion", "final"), ("cnn", "v2")):
            es = [e for e in ents if e["family"] == fam and e["variant"] == var and e["scenario"] == scen and e["subset"] == sub and e["draw"] == 0]
            if not es:
                break
            sel[fam] = (np.mean([e["correct"] for e in es], 0), len({e["train_seed"] for e in es}))
        if len(sel) < 2:
            continue
        est, bs = boot_diff(sel["cnn"][0], sel["diffusion"][0], al)
        eq, lo90, hi90 = tost(bs, MARGIN)
        lo95, hi95 = np.percentile(bs, [2.5, 97.5])
        curve_min = float(max(abs(lo90), abs(hi90)))
        rows.append({"cell": sub if scen == "near_bias" else f"far_bias {sub}", "gap_cnn": gap_points(sel["cnn"][0], al), "gap_diffusion": gap_points(sel["diffusion"][0], al), "cnn_seeds": sel["cnn"][1],
                     "diffusion_seeds": sel["diffusion"][1], "diff_cnn_minus_diffusion": est, "ci95_lo": float(lo95), "ci95_hi": float(hi95), "ci90_lo": lo90,
                     "ci90_hi": hi90, f"equivalent_at_{MARGIN}": eq, "equivalent_at_1.7": bool(lo90 > -1.7 and hi90 < 1.7), "smallest_equivalence_margin": curve_min})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(OUT / "equivalence.csv", index=False)
    (OUT / "summary.md").write_text("# CNN v2 minus diffusion gap, subject bootstrap (seed variance not included), TOST margin %.1f points\n\n```\n" % MARGIN
                                    + df.round(2).to_string(index=False) + "\n```\n")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
