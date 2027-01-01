"""Two-level bootstrap for the CNN v2 gap (aligned minus conflicting accuracy, points), matched-validation checkpoint rule, test split, own images.
Level 1 resamples the trained seeds with replacement, level 2 resamples test subjects (the same subjects for every seed). 5000 draws, rng seed 0.
Also reports the subject-only interval that conditions on the trained seeds (the interval used elsewhere in the paper). With 2 to 4 seeds the
seed level is coarse by nature: the two-level interval is the honest one. Local CPU, seconds, saved predictions only.
Usage: .venv/bin/python scripts/cnn_seed_bootstrap.py   Output: outputs/analysis/xai_cpu/checkpoint_rules/seed_bootstrap.md"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "checkpoint_rules" / "seed_bootstrap.md"
B = 5000


def main():
    cells = {}
    for f in sorted(glob.glob("outputs/kaggle/*/*/outputs/cnn_*_v2_*/seed*/predictions.csv")):
        d = pd.read_csv(f, usecols=["scenario", "subset", "draw", "train_seed", "epoch_rule", "split", "image_set", "filename", "class_label", "bias_label", "pred"])
        d = d[(d.split == "test") & (d.image_set == "own") & (d.epoch_rule == "best_matched_val")].sort_values("filename")
        key = (d.scenario.iloc[0], d.subset.iloc[0], int(d.draw.iloc[0]))
        cells.setdefault(key, {})[int(d.train_seed.iloc[0])] = (d.pred.values == d.class_label.values, (d.class_label == d.bias_label).values)
    rng = np.random.default_rng(0)
    L = ["# CNN gap with seed-level uncertainty (matched-validation rule, points)", "",
         "| scenario | subset | seeds | per-seed gaps | mean | subject-only 95% interval (seeds fixed) | two-level 95% interval (seeds and subjects) |", "|---|---|---|---|---|---|---|"]
    for key in sorted(cells):
        seeds = sorted(cells[key])
        if len(seeds) < 2:
            continue
        ok = np.stack([cells[key][s][0] for s in seeds], 1).astype(float)  # subjects x seeds
        al = cells[key][seeds[0]][1]
        n, S = ok.shape

        def gap(oki, ali):
            return 100 * (oki[ali].mean() - oki[~ali].mean())
        per = [gap(ok[:, j], al) for j in range(S)]
        sub_only, two = [], []
        for _ in range(B):
            i = rng.choice(n, n)
            sub_only.append(np.mean([gap(ok[i, j], al[i]) for j in range(S)]))
            js = rng.choice(S, S)
            two.append(np.mean([gap(ok[i, j], al[i]) for j in js]))
        ci = lambda v: f"[{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]"
        L.append(f"| {key[0]} | {key[1]} d{key[2]} | {S} | {', '.join(f'{x:+.1f}' for x in per)} | {np.mean(per):+.1f} | {ci(sub_only)} | {ci(two)} |")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
