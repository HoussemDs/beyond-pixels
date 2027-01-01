"""T4 (plan v10): twin invariance (causal reliance on the bias) and group robustness from the saved per-subject predictions, CPU, seconds.
For every usable near_bias run of outputs/manifest.csv and every test subject with bias_label 1 (the paired no_bias twin exists):
  margin(x) = evidence for class 1 (CNN: logit_c1 - logit_c0 at the matched-val epoch; diffusion: mean over noise seeds of score_c0 - score_c1,
  the lower denoising error wins), shift = margin(own) - margin(twin) (positive = the bias pushes towards class 1, the training correlation),
  shift_z = shift / SD of the twin margins over the same subjects (unit free, comparable across families),
  flip = prediction on own differs from prediction on twin, and for the conflicting subjects (class 0 with bias) flip_to_wrong.
Group robustness on own images: accuracy per group (class x bias_label), worst-group accuracy, balanced accuracy.
Subject-level bootstrap 95 percent interval per run (2000 draws, seed 0). Per-seed values are kept, never merged into one mean.
Matched no_bias controls need near_bias test images scored by the control model: they arrive with the G1 maps (score_own, score_paired) and are
added by xai_twin_controls (to write after G1). Output: outputs/analysis/xai_cpu/twin/{per_run.csv,summary.md}. Tests: tests/test_twin_invariance.py."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "twin"


def shifts_from_margins(m_own, m_pair, pred_own, pred_pair, label):
    """Per-subject shift and flips (arrays over bias subjects). label: class label (0/1)."""
    shift = m_own - m_pair
    sd = np.std(m_pair)
    z = shift / sd if sd > 0 else np.full_like(shift, np.nan)
    flip = pred_own != pred_pair
    wrong_to_right = (label == 0) & (pred_own == 1) & (pred_pair == 0)  # bias pushes a healthy twin-correct subject to disease
    return shift, z, flip, wrong_to_right


def group_acc(label, bias, correct):
    g = {}
    for c in (0, 1):
        for b in (0, 1):
            m = (label == c) & (bias == b)
            g[f"acc_c{c}_b{b}"] = float(correct[m].mean()) if m.any() else np.nan
    v = [x for x in g.values() if not np.isnan(x)]
    g["worst_group_acc"] = min(v)
    g["balanced_acc"] = float(np.mean(v))
    return g


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def read_cnn(path):
    p = pd.read_csv(path)
    p = p[(p.split == "test") & (p.epoch_rule == "best_matched_val")]
    own = p[p.image_set == "own"].set_index("filename").sort_index()
    pr = p[p.image_set == "paired_nobias"].set_index("filename").sort_index()
    mo, mp = own.logit_c1 - own.logit_c0, pr.logit_c1 - pr.logit_c0
    return own, pr, mo.reindex(own.index).to_numpy(), mp.reindex(own.index).to_numpy()


def read_diffusion(path):
    p = pd.read_csv(path)
    p = p[p.split == "test"].copy()
    p["m"] = p.score_c0 - p.score_c1
    own = p[p.image_set == "own"].groupby("filename").agg(m=("m", "mean"), label=("class_label", "first"), bias=("bias_label", "first")).sort_index()
    pr = p[p.image_set == "paired"].groupby("filename").agg(m=("m", "mean")).sort_index()
    own["pred"] = (own.m > 0).astype(int)  # m = e0 - e1 > 0: class 1 has the lower denoising error
    pr["pred"] = (pr.m > 0).astype(int)
    return own, pr


def run_row(key, own_label, own_bias, m_own, m_pair, pred_own, pred_pair, correct_own):
    bi = own_bias == 1
    shift, z, flip, w2r = shifts_from_margins(m_own[bi], m_pair[bi], pred_own[bi], pred_pair[bi], own_label[bi])
    conf = own_label[bi] == 0
    r = dict(key)
    r.update({"n_bias": int(bi.sum()), "shift_z_mean": float(np.nanmean(z)), "flip_rate": float(flip.mean()),
              "flip_rate_conflicting": float(flip[conf].mean()) if conf.any() else np.nan,
              "to_disease_rate_conflicting": float(w2r[conf].mean()) if conf.any() else np.nan})
    lo, hi = boot_ci(z[~np.isnan(z)])
    r["shift_z_lo"], r["shift_z_hi"] = lo, hi
    r.update(group_acc(own_label, own_bias, correct_own))
    return r


def main():
    rows = []
    for r in csv.DictReader(open(ROOT / "outputs" / "manifest.csv")):
        if r["usable"] != "yes" or r["scenario"] not in ("near_bias", "far_bias"):
            continue
        path = r["pred_csv"] if r["pred_csv"].startswith("/") else str(ROOT / r["pred_csv"])
        if not Path(path).exists():
            path = str(ROOT / "outputs" / "kaggle" / r["pred_csv"])
        if not Path(path).exists():
            print("missing", r["pred_csv"]); continue
        key = {"family": r["family"], "scenario": r["scenario"], "variant": r["protocol"], "subset": r["subset"], "draw": r["draw"], "seed": r["train_seed"],
               "run": r["run"].split("/")[-1][:40]}
        try:
            if r["family"] == "cnn":
                own, pr, mo, mp = read_cnn(path)
                if len(own) != 499 or len(pr) != 499:
                    print("skip", key["run"], len(own), len(pr)); continue
                po, pp = (mo > 0).astype(int), (mp > 0).astype(int)
                lab, bia = own.class_label.to_numpy(), own.bias_label.to_numpy()
                rows.append(run_row(key, lab, bia, mo, mp, po, pp, (po == lab).astype(float)))
            else:
                if "final" not in r["selection"]:  # diffusion: final EMA step 20000 only (no selected-checkpoint rows)
                    continue
                own, pr = read_diffusion(path)
                lab, bia = own.label.to_numpy(), own.bias.to_numpy()
                rows.append(run_row(key, lab, bia, own.m.to_numpy(), pr.m.reindex(own.index).to_numpy(), own.pred.to_numpy(),
                                    pr.pred.reindex(own.index).to_numpy(), (own.pred.to_numpy() == lab).astype(float)))
        except Exception as e:  # keep going, report
            print("FAILED", key["run"], repr(e)[:120])
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(OUT / "per_run.csv", index=False)
    cols = ["family", "scenario", "variant", "subset", "draw", "seed", "run", "n_bias", "shift_z_mean", "shift_z_lo", "shift_z_hi", "flip_rate", "flip_rate_conflicting",
            "to_disease_rate_conflicting", "worst_group_acc", "balanced_acc"]
    s = df.sort_values(["family", "scenario", "variant", "subset", "draw", "seed"])[cols].round(3)
    (OUT / "summary.md").write_text("# Twin invariance and group robustness (per run, never averaged over seeds)\n\n```\n" + s.to_string(index=False) + "\n```\n")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
