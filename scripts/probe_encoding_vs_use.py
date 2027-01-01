"""W5 (plan v10): linear probes on the frozen VAE latents, encoding vs use. CPU, minutes, fixed a priori (the Gate 1b probe: standardised latents,
L2 logistic regression, C = 0.01, nothing tuned, fit on TRAIN only, evaluated on the near_bias TEST own images and their paired no_bias twins).
For each training cell (near_bias full, near_bias r0.95 d0 and the matched no_bias controls full and n740):
  - class probe: accuracy gap aligned minus conflicting on test own images (a linear learner's shortcut use) and the unit-free twin shift
    (probe margin own minus twin over bias subjects, divided by the SD of the twin margins), same estimand as scripts/twin_invariance.py;
  - bias probe (near_bias cells only): AUROC for 'bias present' on own images (bias_label 1) vs bias_label 0, i.e. how linearly encoded the bias is;
    its AUROC on twin images vs the own bias_label 0 images is ~0.5 by construction and not reported.
Latent analyses see about 67 percent of the bias amplitude (Gate 1b). Output outputs/analysis/xai_cpu/probes/{probes.csv,summary.md}. Tests: tests/test_probe_encoding.py."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "probes"
L, S, N0 = ROOT / "data" / "latents", ROOT / "data" / "latents_subsets", ROOT / "data" / "latents_nobias_n740"
CELLS = {"near_bias full": (L / "near_bias_train.pt", "near"), "near_bias r0.95 d0": (S / "near_bias_r0.95_train.pt", "near"),
         "no_bias full": (L / "no_bias_train.pt", "ctrl"), "no_bias n740 (matched to r0.95)": (N0 / "no_bias_train.pt", "ctrl")}


def twin_shift_z(m_own, m_pair):
    sd = np.std(m_pair)
    return float(np.mean(m_own - m_pair) / sd) if sd > 0 else np.nan


def gap_points(correct, aligned):
    return 100 * float(correct[aligned].mean() - correct[~aligned].mean())


def auroc(score, y):
    from scipy.stats import rankdata
    n1 = int(y.sum()); n0 = len(y) - n1
    r = rankdata(score)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    OUT.mkdir(parents=True, exist_ok=True)
    te = torch.load(L / "near_bias_test.pt", weights_only=False)
    tp = torch.load(L / "no_bias_test.pt", weights_only=False)
    Xo, Xp = te["latents"].float().reshape(499, -1).numpy(), tp["latents"].float().reshape(499, -1).numpy()
    y = np.asarray(te["labels"].tolist()).astype(int); b = np.asarray(te["bias_labels"].tolist()).astype(int)
    al = (y == b)
    rows = []
    for name, (path, kind) in CELLS.items():
        d = torch.load(path, weights_only=False)
        X = d["latents"].float().reshape(len(d["latents"]), -1).numpy()
        yt = np.asarray(d["labels"].tolist()).astype(int)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=0.01, max_iter=300).fit(sc.transform(X), yt)
        mo, mp = clf.decision_function(sc.transform(Xo)), clf.decision_function(sc.transform(Xp))
        pred = (mo > 0).astype(int)
        r = {"train_cell": name, "n_train": len(X), "class_acc": float((pred == y).mean()), "gap_points": gap_points((pred == y), al),
             "twin_shift_z": twin_shift_z(mo[b == 1], mp[b == 1])}
        if kind == "near":
            bt = np.asarray(d["bias_labels"].tolist()).astype(int)
            clfb = LogisticRegression(C=0.01, max_iter=300).fit(sc.transform(X), bt)
            r["bias_probe_auroc_own"] = auroc(clfb.decision_function(sc.transform(Xo)), b)
        rows.append(r); print(r, flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "probes.csv", index=False)
    (OUT / "summary.md").write_text("# Linear probes on frozen latents: encoding vs use (test own vs paired twin)\n\n```\n" + df.round(3).to_string(index=False) + "\n```\n")


if __name__ == "__main__":
    main()
