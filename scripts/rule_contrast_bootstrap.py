"""CNN minus diffusion gap under each CNN checkpoint rule, with the same two-level (runs and test subjects) bootstrap as scripts/two_level_bootstrap.py.
The main text uses the matched-validation rule; this adds intervals for the other two saved rules. Diffusion has one rule (final EMA step). Post hoc.
Usage: .venv/bin/python scripts/rule_contrast_bootstrap.py   Output: outputs/analysis/two_level/rule_contrast.csv"""
import csv
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import two_level_bootstrap as TL

RULES = ("best_matched_val", "best_val_loss", "last")
CELLS = (("near full", "near_bias", "full"), ("near r0.80", "near_bias", "r0.80"), ("near r0.95", "near_bias", "r0.95"), ("far full", "far_bias", "full"))


def cnn_cell(R, scen, sub, rule):
    """{draw: [unit, ...]} like Runs.cell, with the CNN gap vectors of one checkpoint rule (registered in R.gap under new keys)."""
    from src.stats.paired_bootstrap import gap_vec
    pos = {f: i for i, f in enumerate(R.fn)}
    seen, out = set(), {}
    for r in csv.DictReader(open(TL.ROOT / "outputs/manifest.csv")):
        if (r["usable"], r["family"], r["protocol"], r["scenario"], r["subset"]) != ("yes", "cnn", "v2", scen, sub):
            continue
        draw, seed = int(r["draw"] or 0), int(r["train_seed"])
        if (draw, seed) in seen:
            continue
        p = TL.ROOT / r["pred_csv"]
        if not p.exists():
            p = TL.ROOT / "outputs" / "kaggle" / r["pred_csv"]
        d = pd.read_csv(p)
        d = d[(d.split == "test") & (d.image_set == "own") & (d.epoch_rule == rule)]
        assert len(d) == R.N, (p, rule, len(d))
        c = np.zeros(R.N)
        idx = np.array([pos[f] for f in d.filename])
        c[idx] = (d.pred.to_numpy() == d.class_label.to_numpy())
        seen.add((draw, seed))
        key = ("cnn:" + rule, scen, sub, draw, seed)
        R.gap[key], R.gap0[key] = gap_vec(R.W, c, R.a), float(gap_vec(R.ones, c, R.a)[0])
        out.setdefault(draw, []).append(((1.0, key),))
    return {d: sorted(us, key=lambda u: u[0][1][4]) for d, us in out.items()}  # seed order, as in Runs.cell


def plain_runs(B):
    """TL.Runs restricted to plain diffusion runs (protocol v1). The manifest also lists group-balanced diffusion runs with the same seed keys, which must not be averaged in."""
    import src.stats.paired_bootstrap as PB
    orig = PB.from_manifest
    rows = list(csv.DictReader(open(TL.ROOT / "outputs/manifest.csv")))
    with tempfile.NamedTemporaryFile("w", dir=TL.ROOT / "outputs", suffix=".csv", delete=False, newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(r for r in rows if r["family"] != "diffusion" or r["protocol"] == "v1")
    PB.from_manifest = lambda _, root: orig(f.name, root)
    try:
        return TL.Runs(B)
    finally:
        PB.from_manifest = orig
        Path(f.name).unlink()


def main(B=5000):
    R = plain_runs(B)
    rows = []
    for tag, scen, sub in CELLS:
        dif = R.cell("diffusion", scen, sub)
        dp, dfx, dtw = TL.cell_est(R, "gap", dif, f"diffusion {tag} all")
        for rule in RULES:
            cnn = cnn_cell(R, scen, sub, rule)
            cp, cfx, ctw = TL.cell_est(R, "gap", cnn, f"cnn {tag} all")
            two, fix = 100 * (ctw - dtw), 100 * (cfx - dfx)
            rows.append(dict(cell=tag, rule=rule, n_cnn=sum(map(len, cnn.values())), n_diff=sum(map(len, dif.values())), cnn_gap=100 * cp, diff_gap=100 * dp,
                             contrast=100 * (cp - dp), two_lo=np.percentile(two, 2.5), two_hi=np.percentile(two, 97.5),
                             sub_lo=np.percentile(fix, 2.5), sub_hi=np.percentile(fix, 97.5)))
    df = pd.DataFrame(rows).round(2)
    df.to_csv(TL.OUT / "rule_contrast.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
