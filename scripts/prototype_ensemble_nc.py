"""Prototype and sensitivity companion of prototype_ensemble.py (CPU only), after To et al. 2026 (DPE-Former, IJCARS).
Idea taken from To et al.: several classifiers, each fit on a subset balanced over (class x bias group), then combined.
Here: NOT DPE-Former (no prototypes, no transformer, no GPU) and NOT the diffusion classifier; a linear analogue on frozen latents.
Fixed a priori, nothing tuned on test: logistic regression on standardised latents with C=0.01 (the Gate 1b probe setting, as in
scripts/latent_baselines.py); K=10 members; each member draws m subjects per group without replacement, m = size of the smallest
(class x bias) group of the training cell; member seeds 0..9; members averaged on the logit margin. Baseline: one logistic
regression on all training subjects (same C). Test set: near_bias test; twin = no_bias test with the same filename.
Metrics: accuracy, per-group accuracy, worst-group accuracy, twin shift_z (as scripts/twin_invariance.py: margin(own) - margin(twin)
over bias subjects, divided by the SD of the twin margins) and flip rate. Subject-level bootstrap 95% CI (2000, seed 0) for shift_z and worst-group.
Runs ONLY as a Kaggle CPU kernel (no GPU quota), dataset beyond-pixels-latents-all (flat directory). Output: /kaggle/working/outputs/prototype_ensemble.{json,md}\nLaunch: scripts/launch_kaggle.py --account pro --slug beyond-pixels-proto-nc --code-file scripts/prototype_ensemble_nc.py --gpu none --datasets beyond-pixels-latents-all"""
import json
import os
import sys

import glob
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

OUT_DIR = "/kaggle/working/outputs"  # PLACEHOLDER: runs on a Kaggle CPU kernel only, never on a local machine
_hit = glob.glob("/kaggle/input/**/near_bias_test.pt", recursive=True)
if not _hit:
    sys.exit("run this on a Kaggle CPU kernel with dataset beyond-pixels-latents-all attached")
L = S = os.path.dirname(_hit[0])
K, C, B = 10, 0.01, 2000
CONFIGS = [('nearest-class-mean K=10', 'nc', 10), ('logistic K=5 (sensitivity)', 'lr', 5), ('logistic K=20 (sensitivity)', 'lr', 20)]  # fixed a priori, all reported, none selected
CELLS = {"near_bias full": f"{L}/near_bias_train.pt"}
for r in ("0.95", "0.80"):
    CELLS[f"near_bias r{r} d0"] = f"{S}/near_bias_r{r}_train.pt"
    for d in (1, 2):
        CELLS[f"near_bias r{r} d{d}"] = f"{S}/near_bias_r{r}_d{d}_train.pt"


def flat(d):
    return d["latents"].float().reshape(len(d["latents"]), -1).numpy().astype(np.float64)


def fit(X, y, mu, sd, kind="lr"):
    if kind == "nc":
        return NCM((X - mu) / sd, y)
    return LogisticRegression(C=C, max_iter=1000).fit((X - mu) / sd, y)


class NCM:
    """Nearest class mean (prototype per class) on standardised latents; margin = distance to class 0 minus distance to class 1."""
    def __init__(self, X, y):
        self.m = [X[y == c].mean(0) for c in (0, 1)]


def margin(clf, X, mu, sd):
    Z = (X - mu) / sd
    if isinstance(clf, NCM):
        return np.linalg.norm(Z - clf.m[0], axis=1) - np.linalg.norm(Z - clf.m[1], axis=1)
    return clf.decision_function(Z)  # > 0 means class 1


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


def main():
    te = torch.load(f"{L}/near_bias_test.pt", weights_only=False)
    tw = torch.load(f"{L}/no_bias_test.pt", weights_only=False)
    assert te["filenames"] == tw["filenames"]
    Xo, Xt = flat(te), flat(tw)
    y, b = te["labels"].numpy(), te["bias_labels"].numpy()
    res = {}
    for name, path in CELLS.items():
        if not os.path.exists(path):
            print("skip", name)
            continue
        tr = torch.load(path, weights_only=False)
        X, ytr, btr = flat(tr), tr["labels"].numpy(), tr["bias_labels"].numpy()
        mu, sd = X.mean(0), X.std(0) + 1e-6
        sizes = {f"c{c}b{g}": int(((ytr == c) & (btr == g)).sum()) for c in (0, 1) for g in (0, 1)}
        m = min(sizes.values())
        res[name] = dict(train_group_sizes=sizes, members_per_group=m)
        for cname, kind, kk in CONFIGS:
            single = fit(X, ytr, mu, sd, kind)
            mo_s, mt_s = margin(single, Xo, mu, sd), margin(single, Xt, mu, sd)
            mo_e, mt_e = np.zeros(len(y)), np.zeros(len(y))
            for k in range(kk):
                rk = np.random.default_rng(k)
                idx = np.concatenate([rk.choice(np.flatnonzero((ytr == c) & (btr == g)), m, replace=False) for c in (0, 1) for g in (0, 1)])
                clf = fit(X[idx], ytr[idx], mu, sd, kind)
                mo_e += margin(clf, Xo, mu, sd) / kk
                mt_e += margin(clf, Xt, mu, sd) / kk
            res[name][cname] = dict(single=metrics(mo_s, mt_s, y, b, np.random.default_rng(0)),
                                    balanced_ensemble=metrics(mo_e, mt_e, y, b, np.random.default_rng(0)))
            r = res[name][cname]
            print(name, cname, "single wg %.3f shift %.2f | ens wg %.3f shift %.2f" % (
                r["single"]["worst_group"], r["single"]["shift_z"], r["balanced_ensemble"]["worst_group"], r["balanced_ensemble"]["shift_z"]), flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(res, open(f"{OUT_DIR}/prototype_ensemble_nc.json", "w"), indent=1)
    with open(f"{OUT_DIR}/prototype_ensemble_nc.md", "w") as f:
        f.write("# Group-balanced ensemble on frozen latents (analogue of To et al. 2026; not DPE-Former)\n\n")
        f.write("K=10 members, logistic regression C=0.01, members balanced over class x bias group, near_bias test, twin = no_bias test.\n\n")
        f.write("| cell | m per group | config | model | acc | worst-group acc [95% CI] | twin shift_z [95% CI] | flip |\n|---|---|---|---|---|---|---|---|\n")
        for n, r in res.items():
            for cname, _, _ in CONFIGS:
                for k, lab in (("single", "one model, all data"), ("balanced_ensemble", "balanced ensemble")):
                    v = r[cname][k]
                    f.write(f"| {n} | {r['members_per_group']} | {cname} | {lab} | {v['acc']:.3f} | {v['worst_group']:.3f} [{v['worst_group_ci'][0]:.3f}, {v['worst_group_ci'][1]:.3f}] | "
                            f"{v['shift_z']:.2f} [{v['shift_z_ci'][0]:.2f}, {v['shift_z_ci'][1]:.2f}] | {v['flip']:.2f} |\n")


if __name__ == "__main__":
    main()
