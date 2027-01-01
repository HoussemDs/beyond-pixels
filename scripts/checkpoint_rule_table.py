"""CNN v2 gap (aligned minus conflicting accuracy, points) by checkpoint selection rule and per seed, with seed mean, SD and range per cell.
Rules: best_matched_val (primary, S1), best_val_loss, last. Test split, own images. Local CPU, seconds.
Usage: .venv/bin/python scripts/checkpoint_rule_table.py   Output: outputs/analysis/xai_cpu/checkpoint_rules/{per_seed.csv,summary.md}"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "checkpoint_rules"
RULES = ("best_matched_val", "best_val_loss", "last")


def main():
    rows = []
    for f in sorted(glob.glob("outputs/kaggle/*/*/outputs/cnn_*_v2_*/seed*/predictions.csv")):
        d = pd.read_csv(f, usecols=["scenario", "subset", "draw", "train_seed", "epoch_rule", "split", "image_set", "class_label", "bias_label", "pred"])
        d = d[(d.split == "test") & (d.image_set == "own")]
        for rule, g in d.groupby("epoch_rule"):
            al = g.class_label == g.bias_label
            ok = g.pred == g.class_label
            rows.append(dict(scenario=g.scenario.iloc[0], subset=g.subset.iloc[0], draw=int(g.draw.iloc[0]), seed=int(g.train_seed.iloc[0]), rule=rule,
                             acc=100 * ok.mean(), gap=100 * (ok[al].mean() - ok[~al].mean()), n=len(g)))
    df = pd.DataFrame(rows).drop_duplicates(["scenario", "subset", "draw", "seed", "rule"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.round(2).to_csv(OUT / "per_seed.csv", index=False)
    L = ["# CNN v2 gap by checkpoint rule (test, own images, points). Seeds are never merged: mean, SD (n-1) and range over seeds are shown.", "",
         "| scenario | subset | draw | rule | n seeds | per-seed gaps | mean | SD | min | max |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (sc, sub, dr, rule), g in sorted(df.groupby(["scenario", "subset", "draw", "rule"]), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], RULES.index(kv[0][3]) if kv[0][3] in RULES else 9)):
        v = g.sort_values("seed").gap.values
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
        L.append(f"| {sc} | {sub} | {dr} | {rule} | {len(v)} | {', '.join(f'{x:+.1f}' for x in v)} | {v.mean():+.1f} | {sd:.1f} | {v.min():+.1f} | {v.max():+.1f} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
