"""Classifier families on the same frozen VAE latents (Kaggle CPU kernel only): which classifier reads the latents decides how much it uses the bias.
Tests the claim of the paper on the SAME latents, twin shift and worst-group accuracy per classifier, per cell.
Classifiers, all fixed a priori (the settings of scripts/latent_baselines.py plus nearest class mean), no tuning on test:
  logistic C=0.01 on standardised latents (discriminative, linear); Gaussian shared covariance, ridge 0.01, raw latents (generative class-conditional,
  covariance-aware); nearest class mean on standardised and on raw latents (generative, isotropic); k-NN k=1, 5, 15 on raw latents (local, isotropic).
Margin (> 0 = class 1): logistic decision function; Gaussian log posterior odds (clipped 1e-12); NCM distance to class 0 minus to class 1;
k-NN fraction of class-1 neighbours minus 0.5. Twin shift and worst-group as scripts/twin_invariance.py (bootstrap 2000 over test subjects, seed 0).
Cells: shipped subset files (draws 0 to 2 at r0.80 and r0.95) and the full split of each scenario in FULL_SCENARIOS.
Placeholders: OUT_DIR, FULL_SCENARIOS, DRAWS.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(3)
OUT_DIR = "/kaggle/working/outputs"  # PLACEHOLDER
FULL_SCENARIOS = ["near_bias"]  # PLACEHOLDER
DRAWS = [0, 1, 2]  # PLACEHOLDER: shipped subset draws (near_bias r0.80 and r0.95); [] to skip
B = 2000
KS = (1, 5, 15)


def fit_gaussian(X, y, ridge=1e-2):
    classes = np.array([0, 1])
    counts = np.array([(y == c).sum() for c in classes], dtype=np.float64)
    means = np.stack([X[y == c].mean(axis=0) for c in classes])
    Xc = X - means[y]
    n_dof = X.shape[0] - 2
    a = ridge * (Xc ** 2).sum() / (n_dof * X.shape[1])
    Kg = Xc @ Xc.T
    M = np.linalg.solve(Kg + n_dof * a * np.eye(Kg.shape[0]), np.eye(Kg.shape[0]))
    return dict(means=means, Xc=Xc, M=M, a=a, lp=np.log(counts / counts.sum()))


def gauss_margin(m, Z, chunk=256):
    out = np.empty(len(Z))
    for s in range(0, len(Z), chunk):
        zb = Z[s:s + chunk]
        lg = []
        for c in (0, 1):
            d = zb - m["means"][c]
            k = d @ m["Xc"].T
            quad = (np.sum(d * d, axis=1) - np.sum((k @ m["M"]) * k, axis=1)) / m["a"]
            lg.append(-0.5 * quad + m["lp"][c])
        lg = np.stack(lg, 1)
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(1, keepdims=True)
        out[s:s + chunk] = np.log(p[:, 1] + 1e-12) - np.log(p[:, 0] + 1e-12)
    return out


def margins(X, y, Xs):
    """Return {name: [margin on each array of Xs]} for every classifier."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    S = lambda Z: (Z - mu) / sd
    res = {}
    lr = LogisticRegression(C=0.01, max_iter=1000).fit(S(X), y)
    res["logistic C=0.01 (standardised)"] = [lr.decision_function(S(Z)) for Z in Xs]
    g = fit_gaussian(X, y)
    res["Gaussian shared covariance (raw)"] = [gauss_margin(g, Z) for Z in Xs]
    for nm, T in (("nearest class mean (standardised)", S), ("nearest class mean (raw)", lambda Z: Z)):
        m = [T(X)[y == c].mean(0) for c in (0, 1)]
        res[nm] = [np.linalg.norm(T(Z) - m[0], axis=1) - np.linalg.norm(T(Z) - m[1], axis=1) for Z in Xs]
    Xt = torch.from_numpy(X)
    for k in KS:
        outs = []
        for Z in Xs:
            D = torch.cdist(torch.from_numpy(Z), Xt)
            idx = D.topk(k, largest=False).indices.numpy()
            outs.append(y[idx].mean(1) - 0.5)
        res[f"{k}-NN (raw)"] = outs
    return res


def find(name):
    h = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not h:
        sys.exit(f"missing {name}: attach the latents datasets")
    return h[0]


def flat(d):
    return d["latents"].float().reshape(len(d["latents"]), -1).numpy().astype(np.float64)


def metrics(m_own, m_twin, y, b, rng):
    pred = (m_own > 0).astype(int)
    groups = {f"c{c}b{g}": float((pred[(y == c) & (b == g)] == c).mean()) for c in (0, 1) for g in (0, 1)}
    bi = b == 1
    sh = (m_own[bi] - m_twin[bi]) / np.std(m_twin[bi])
    flip = float(((m_own[bi] > 0) != (m_twin[bi] > 0)).mean())
    # bootstrap over test subjects (bias subjects for shift, all for worst group)
    idx_all = np.arange(len(y))
    wg_b, sh_b = [], []
    for _ in range(B):
        i = rng.choice(idx_all, len(idx_all))
        yy, bb, pp = y[i], b[i], pred[i]
        wg_b.append(min((pp[(yy == c) & (bb == g)] == c).mean() for c in (0, 1) for g in (0, 1)))
        j = rng.choice(np.flatnonzero(bi), bi.sum())
        sh_b.append(((m_own[j] - m_twin[j]) / np.std(m_twin[j])).mean())
    return dict(acc=float((pred == y).mean()), groups=groups, worst_group=min(groups.values()),
                worst_group_ci=[float(np.percentile(wg_b, 2.5)), float(np.percentile(wg_b, 97.5))],
                shift_z=float(sh.mean()), shift_z_ci=[float(np.percentile(sh_b, 2.5)), float(np.percentile(sh_b, 97.5))], flip=flip)


def run_cell(name, X, y, Xo, Xt, yte, bte, out):
    out[name] = {}
    ms = margins(X, y, [Xo, Xt])
    for cname, (mo, mt) in ms.items():
        r = metrics(mo, mt, yte, bte, np.random.default_rng(0))
        out[name][cname] = r
        print(name, "|", cname, "| wg %.3f ts %.2f gapacc %.3f" % (r["worst_group"], r["shift_z"], r["acc"]), flush=True)
    json.dump(out, open(f"{OUT_DIR}/prototype_family.json", "w"), indent=1)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tw = torch.load(find("no_bias_test.pt"), weights_only=False)
    Xt = flat(tw)
    out = {}
    for scen in FULL_SCENARIOS:
        te = torch.load(find(f"{scen}_test.pt"), weights_only=False)
        tr = torch.load(find(f"{scen}_train.pt"), weights_only=False)
        assert te["filenames"] == tw["filenames"]
        run_cell(f"{scen} full", flat(tr), tr["labels"].numpy(), flat(te), Xt, te["labels"].numpy(), te["bias_labels"].numpy(), out)
    if DRAWS:
        te = torch.load(find("near_bias_test.pt"), weights_only=False)
        Xo, yte, bte = flat(te), te["labels"].numpy(), te["bias_labels"].numpy()
        for tag in ("0.80", "0.95"):
            for d in DRAWS:
                tr = torch.load(find(f"near_bias_r{tag}{'' if d == 0 else f'_d{d}'}_train.pt"), weights_only=False)
                run_cell(f"near_bias r{tag} d{d}", flat(tr), tr["labels"].numpy(), Xo, Xt, yte, bte, out)


if __name__ == "__main__":
    main()
