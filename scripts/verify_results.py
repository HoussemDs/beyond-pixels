#!/usr/bin/env python3
"""Recompute every usable run's accuracy gap from its saved per-subject test predictions and compare it with outputs/manifest.csv.

Run from the repository root: python scripts/verify_results.py    (CPU, seconds; needs numpy and pandas)
Gap = accuracy on bias-aligned minus bias-conflicting test subjects. Exits non-zero on any mismatch.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOL = 6e-5  # the run table stores four decimals


def own_test_rows(d, selection):
    """The subjects' own images of the test split: first noise seed (diffusion), the run's checkpoint rule (CNN)."""
    if "image_set" in d:
        d = d[d.image_set == ("own" if "own" in set(d.image_set) else d.image_set.iloc[0])]
    if "split" in d:
        d = d[d.split == "test"]
    if "noise_seed" in d:
        d = d[d.noise_seed == d.noise_seed.min()]
    if "epoch_rule" in d and d.epoch_rule.nunique() > 1:
        rule = "best_matched_val" if str(selection).startswith("best_matched_val") else "best_val_loss"
        d = d[d.epoch_rule == rule]
    return d


def main():
    runs = pd.read_csv(ROOT / "outputs/manifest.csv")
    runs = runs[runs.usable == "yes"]
    bad = []
    for r in runs.itertuples():
        d = own_test_rows(pd.read_csv(ROOT / r.pred_csv), r.selection)
        aligned = d.class_label == d.bias_label
        correct = d.pred == d.class_label
        gap = correct[aligned].mean() - correct[~aligned].mean()
        if len(d) != 499 or not abs(gap - float(r.gap)) <= TOL:
            bad.append(f"{r.run}: {len(d)} subjects, recomputed gap {gap:.4f}, run table {r.gap}")
    for line in bad:
        print("MISMATCH", line)
    print(f"{len(runs)} runs recomputed from per-subject predictions, {len(bad)} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
