"""Margin-push test (Kaggle CPU kernel only). Claim checked: a probe trained WITHOUT the bias still shows a gap on
biased test images (+12.7 at the matched cell), 'possibly because the bias features push its margin; untested'.
Test, on the frozen latents, for logistic probes (C=0.01, standardised) trained on no_bias full and no_bias n740 (matched to r0.95):
  gap_own   = aligned-minus-conflicting accuracy (points) on the near_bias test images (bias present);
  gap_twin  = the same on the paired no_bias test images (bias removed, same subjects, same aligned/conflicting labels);
  push      = mean over bias subjects of margin(own) - margin(twin), in SD of the twin margins, overall and by class;
  gap_const = gap recomputed from margin(twin) + one constant c on the bias subjects only, c = the mean push (a uniform nudge toward class 1,
              which carries no information about the class).
Reading: if gap_twin is about zero and gap_const reproduces gap_own, the no-bias gap is a uniform margin push, not learned reliance. If the push
differs by class or gap_const misses gap_own, something else is going on. Bootstrap over test subjects (2000, seed 0).
Placeholders: OUT_DIR. Runs ONLY as a Kaggle CPU kernel (dataset beyond-pixels-latents-all only; the n740 dataset has a clashing file name)."""
import glob
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

OUT_DIR = "/kaggle/working/outputs"  # PLACEHOLDER
B = 2000


def find(name):
    h = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not h:
        sys.exit(f"missing {name}")
    return h[0]


def flat(d):
    return d["latents"].float().reshape(len(d["latents"]), -1).numpy().astype(np.float64)


def gap(correct, aligned):
    return 100 * (correct[aligned].mean() - correct[~aligned].mean())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    te = torch.load(find("near_bias_test.pt"), weights_only=False)
    tw = torch.load(find("no_bias_test.pt"), weights_only=False)
    assert te["filenames"] == tw["filenames"]
    Xo, Xt = flat(te), flat(tw)
    y, b = te["labels"].numpy(), te["bias_labels"].numpy()
    aligned, bi = y == b, b == 1
    res = {}
    cells = {"no_bias full": "no_bias_train.pt", "no_bias matched to r0.95 (n740)": "no_bias_r0.95_d0_train.pt", "near_bias full (reference, biased)": "near_bias_train.pt"}
    rng = np.random.default_rng(0)
    for name, f in cells.items():
        tr = torch.load(find(f), weights_only=False)
        X, ytr = flat(tr), tr["labels"].numpy()
        mu, sd = X.mean(0), X.std(0) + 1e-6
        clf = LogisticRegression(C=0.01, max_iter=1000).fit((X - mu) / sd, ytr)
        mo, mt = clf.decision_function((Xo - mu) / sd), clf.decision_function((Xt - mu) / sd)
        z = np.std(mt[bi])

        def stats(idx):
            o, t = mo[idx], mt[idx]
            push = ((o - t)[bi[idx]]).mean() / np.std(t[bi[idx]])
            c = (o - t)[bi[idx]].mean()
            t_c = t.copy()
            t_c[bi[idx]] += c
            return dict(gap_own=gap(((o > 0).astype(int) == y[idx]), aligned[idx]), gap_twin=gap(((t > 0).astype(int) == y[idx]), aligned[idx]),
                        gap_const=gap(((t_c > 0).astype(int) == y[idx]), aligned[idx]), push=push,
                        push_class0=((o - t)[bi[idx] & (y[idx] == 0)]).mean() / np.std(t[bi[idx]]),
                        push_class1=((o - t)[bi[idx] & (y[idx] == 1)]).mean() / np.std(t[bi[idx]]))
        full = stats(np.arange(len(y)))
        boots = [stats(rng.choice(len(y), len(y))) for _ in range(B)]
        ci = {k: [float(np.percentile([r[k] for r in boots], 2.5)), float(np.percentile([r[k] for r in boots], 97.5))] for k in full}
        res[name] = {k: dict(value=float(v), ci=ci[k]) for k, v in full.items()}
        print(name, {k: round(float(v), 2) for k, v in full.items()}, flush=True)
    json.dump(res, open(f"{OUT_DIR}/margin_push.json", "w"), indent=1)


if __name__ == "__main__":
    main()
