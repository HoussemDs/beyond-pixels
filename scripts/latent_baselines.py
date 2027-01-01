"""kNN, logistic regression and class-conditional Gaussian baselines on the VAE latents.
Usage: .venv/bin/python scripts/latent_baselines.py [--cells name,...] [--out outputs/analysis]
Fixed a priori, nothing tuned on test: kNN k in {1,5,15} euclidean on raw flattened latents; logistic regression on
standardised latents with C=0.01 (the Gate 1b probe setting); Gaussian = src/models/gaussian_classifier.py (shared
covariance, ridge 0.01, its default). Also: test accuracy by quintile of the distance to the nearest training volume,
with the saved diffusion/CNN per-subject predictions in the same bins where they exist.
One cell at a time in memory (float32 latents, about 150 MB). Writes latent_baselines.{md,json}.
"""
import argparse
import csv
import glob
import json
import os
import sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(3)
L, S, N0 = "data/latents", "data/latents_subsets", "data/latents_nobias_n740"
CELLS = {
    "no_bias full": (f"{L}/no_bias_train.pt", f"{L}/no_bias_test.pt"),
    "near_bias full": (f"{L}/near_bias_train.pt", f"{L}/near_bias_test.pt"),
    "near_bias r0.95 d0": (f"{S}/near_bias_r0.95_train.pt", f"{L}/near_bias_test.pt"),
    "near_bias r0.80 d0": (f"{S}/near_bias_r0.80_train.pt", f"{L}/near_bias_test.pt"),
    "no_bias n740": (f"{N0}/no_bias_train.pt", f"{L}/no_bias_test.pt"),
    "near_bias r0.95 d1": (f"{S}/near_bias_r0.95_d1_train.pt", f"{L}/near_bias_test.pt"),
    "near_bias r0.95 d2": (f"{S}/near_bias_r0.95_d2_train.pt", f"{L}/near_bias_test.pt"),
    "near_bias r0.80 d1": (f"{S}/near_bias_r0.80_d1_train.pt", f"{L}/near_bias_test.pt"),
    "near_bias r0.80 d2": (f"{S}/near_bias_r0.80_d2_train.pt", f"{L}/near_bias_test.pt"),
}
# saved per-subject predictions of the real models for the same cell (test order), averaged over seeds
MODEL_CSV = {
    "no_bias full": [("diffusion", "account-b/eval-no-bias*"), ("cnn", "account-a/cnn-no-bias*")],
    "near_bias full": [("diffusion", "account-a/eval-near-bias*"), ("cnn", "account-a/cnn-near-bias-s*")],
    "near_bias r0.95 d0": [("diffusion", "account-a/eval-near-r095*"), ("cnn", "account-a/cnn-near-r095*")],
}


def flat(d):
    return d["latents"].float().reshape(len(d["latents"]), -1)


def knn_pred(Xtr, ytr, Xte, ks=(1, 5, 15)):
    D = torch.cdist(Xte, Xtr)
    dmin, _ = D.min(1)
    order = D.topk(max(ks), largest=False).indices
    out = {k: (ytr[order[:, :k]].float().mean(1) > 0.5).long() for k in ks}
    return out, dmin.numpy()


def lr_pred(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=0.01, max_iter=1000).fit(((Xtr - mu) / sd).numpy().astype(np.float64), ytr.numpy())
    return torch.from_numpy(clf.predict(((Xte - mu) / sd).numpy().astype(np.float64))).long()


def gauss_pred(Xtr, ytr, Xte):
    from src.models.gaussian_classifier import fit_gaussian_classifier, predict_proba
    m = fit_gaussian_classifier(Xtr.numpy(), ytr.numpy(), ridge=1e-2)
    return torch.from_numpy(predict_proba(m, Xte.numpy()).argmax(1)).long()


def stats(pred, y, al):
    c = (pred == y).numpy().astype(float)
    a = al.numpy()
    return c, dict(acc=c.mean(), aligned=c[a].mean(), conflicting=c[~a].mean(), gap=c[a].mean() - c[~a].mean())


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


def model_correct(pattern, root="outputs/kaggle"):
    fs = sorted(glob.glob(f"{root}/{pattern}/outputs/**/*predictions*.csv", recursive=True))
    fs = [f for f in fs if "mlartifacts" not in f and "rescored" not in f]
    if not fs:
        return None, 0
    return np.mean([[int(r["correct"]) for r in csv.DictReader(open(f))] for f in fs], 0), len(fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--out", default="outputs/analysis")
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    rng = np.random.default_rng(20261112)
    W = None
    res = {}
    for name in a.cells.split(","):
        trf, tef = CELLS[name]
        if not (os.path.exists(trf) and os.path.exists(tef)):
            print("skip", name, "missing file")
            continue
        tr, te = torch.load(trf, weights_only=False), torch.load(tef, weights_only=False)
        Xtr, Xte = flat(tr), flat(te)
        ytr, y = tr["labels"].long(), te["labels"].long()
        al = te["bias_labels"].long() == y
        n = len(y)
        if W is None:
            W = rng.multinomial(n, np.full(n, 1 / n), size=a.B).astype(np.float64)
        preds, dmin = knn_pred(Xtr, ytr, Xte)
        P = {f"{k}-NN (raw latent)": v for k, v in preds.items()}
        P["logistic regression C=0.01"] = lr_pred(Xtr, ytr, Xte)
        P["Gaussian shared-cov ridge 0.01"] = gauss_pred(Xtr, ytr, Xte)
        r = dict(n_train=len(ytr), train_phi=float(np.corrcoef(ytr.numpy(), tr["bias_labels"].numpy())[0, 1]), clf={}, bins={})
        C = {}
        for k, p in P.items():
            c, s = stats(p, y, al)
            C[k] = c
            aa = al.numpy().astype(float)
            g = (W @ (c * aa)) / (W @ aa) - (W @ (c * (1 - aa))) / (W @ (1 - aa))
            s.update(gap_lo=float(np.percentile(g, 2.5)), gap_hi=float(np.percentile(g, 97.5)))
            r["clf"][k] = s
        # V1: accuracy by quintile of distance to the nearest training volume
        edges = np.quantile(dmin, np.linspace(0, 1, 6))
        b = np.minimum(np.searchsorted(edges, dmin, side="right") - 1, 4)
        for fam, pat in MODEL_CSV.get(name, []):
            c, k = model_correct(pat)
            if c is not None:
                C[f"{fam} (saved, {k} run{'s' if k > 1 else ''})"] = c
        absD = np.abs([float(x["effect_dst"]) for x in csv.DictReader(open("data/simba_jamia2024/test.csv"))])
        r["dist"] = dict(edges=edges.tolist(), median=float(np.median(dmin)), count=np.bincount(b, minlength=5).tolist(),
                         rho_absD=float(np.corrcoef(ranks(dmin), ranks(absD))[0, 1]))
        for k, c in C.items():
            r["bins"][k] = dict(acc=[float(c[b == i].mean()) for i in range(5)],
                                spearman_dist_vs_correct=float(np.corrcoef(ranks(dmin), ranks(c))[0, 1]))
        res[name] = r
        print(name, {k: round(v["acc"], 3) for k, v in r["clf"].items()}, flush=True)
        del tr, te, Xtr, Xte
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f"{a.out}/latent_baselines.json", "w"), indent=1)
    open(f"{a.out}/latent_baselines.md", "w").write(render(res))


def render(res):
    p = lambda x: f"{100 * x:.1f}"
    L = ["# Latent-space baselines", "",
         "Test split, 499 volumes (363 aligned, 136 conflicting). Train sets as named; the test latents are the matching scenario. "
         "Percent. Gap CI: paired bootstrap over test subjects, 5000 resamples. Everything is a single deterministic fit "
         "(no seeds, no tuning on test): kNN k in {1,5,15}, euclidean on raw flattened latents (35,640 dims); logistic regression on "
         "standardised latents, C = 0.01 (Gate 1b probe setting, fixed before this run); Gaussian = shared pooled covariance, ridge 0.01 "
         "(`src/models/gaussian_classifier.py` default). These are not capacity-matched to the CNN or the diffusion classifier; they say "
         "how much of the task a distance-to-training-volumes or linear rule already solves (S4 control naming: "
         "'capacity-and-optimiser-different').", "",
         "## Accuracy, aligned, conflicting, gap", "",
         "| train cell | n train | train phi | classifier | acc | aligned | conflicting | gap [CI] |", "|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        for k, s in r["clf"].items():
            L.append(f"| {name} | {r['n_train']} | {r['train_phi']:.2f} | {k} | {p(s['acc'])} | {p(s['aligned'])} | {p(s['conflicting'])} | "
                     f"{100 * s['gap']:+.1f} [{100 * s['gap_lo']:+.1f}, {100 * s['gap_hi']:+.1f}] |")
    L += ["", "## V1: test accuracy by distance to the nearest training volume", "",
          "Distance = euclidean distance in raw latent space from each test volume to its nearest training volume of the same cell. "
          "Bins are quintiles of that distance (about 100 test volumes each). Rows from saved model predictions use the same bins "
          "(their training sets are the full or r0.95 cell, so the bins match). Spearman rho: rank correlation of distance with "
          "correctness (negative: farther volumes are classified worse). Oracle ceiling is about 85, so differences between bins of "
          "a few points are within noise (SE of a bin accuracy about 3.5 points). CONFOUND: distance is correlated with the size of the "
          "disease score |effect_dst| (extreme volumes lie far from the bulk and are easy), shown per cell, so a flat or rising curve does "
          "not show that far-from-train volumes are generalised to; the curve is descriptive. Anatomy is one scalar (isv_dst): median "
          "nearest-train |dS| = 0.0012 (V1), so every test volume has a near-identical-anatomy training volume.", ""]
    for name, r in res.items():
        d = r["dist"]
        L += [f"### {name}", f"Median nearest-train distance {d['median']:.1f}; quintile edges " + ", ".join(f"{e:.1f}" for e in d["edges"]) +
              f"; counts {d['count']}; Spearman(distance, |disease score|) {d['rho_absD']:+.2f}", "", "| model | Q1 nearest | Q2 | Q3 | Q4 | Q5 farthest | Spearman rho |", "|---|---|---|---|---|---|---|"]
        for k, b in r["bins"].items():
            L.append(f"| {k} | " + " | ".join(p(x) for x in b["acc"]) + f" | {b['spearman_dist_vs_correct']:+.2f} |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
