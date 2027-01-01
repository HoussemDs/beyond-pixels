"""Group-balanced ensemble v2 (Kaggle CPU kernel only), after To et al. 2026; answers the four caveats of v1:
 (1) ORACLE GROUPS: besides the oracle ensemble (groups from the bias label), a HIDDEN-GROUP ensemble that never reads the bias label:
     5-fold stratified out-of-fold predictions of a logistic probe (C=0.01) on the training latents; pseudo-group = (class, out-of-fold
     correct or wrong); members balanced over the four pseudo-groups, m = size of the smallest pseudo-group (JTT-style error set; the
     bias label is used ONLY to report how well the pseudo-groups recover the conflicting subjects, never to build anything).
 (3) SHIFT NEAR ZERO BY CONSTRUCTION: with hidden groups the bias is not known to the method, so a shift near zero is a result.
 (4) r0.95 NOISE: 10 subset draws (D = 0..9) instead of 3, built in the kernel exactly as scripts/make_corr_subsets.py (rng = default_rng(D),
     tags 0.80 then 0.95, aligned rows kept, k = 40 / 9 conflicting rows per class); draws 0 to 2 are checked row by row against the
     shipped subset files (assert). Report mean and range over draws.
Fixed a priori: logistic C=0.01 on standardised latents, K=10 members, member seeds 0..9, OOF folds 5 (seed 0). Nothing tuned on test.
Placeholders: DRAWS, FULL_SCENARIOS, OUT_DIR. Test set: <scenario> test, twin = no_bias test (same filenames).
Caveat (2) NOT fixed: still a linear analogue on frozen latents, not DPE-Former and not the diffusion classifier.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(3)
OUT_DIR = "/kaggle/working/outputs"  # PLACEHOLDER
DRAWS = [0, 1, 2, 3, 4]  # PLACEHOLDER: subset draws for r0.80 and r0.95 (near_bias)
FULL_SCENARIOS = ["near_bias"]  # PLACEHOLDER: full-split cells (near_bias, far_bias)
TARGETS = {"0.80": 40, "0.95": 9}
K, C, B, FOLDS = 10, 0.01, 2000, 5


def find(name):
    h = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not h:
        sys.exit(f"missing {name}: attach the latents datasets")
    return h[0]


def flat(d):
    return d["latents"].float().reshape(len(d["latents"]), -1).numpy().astype(np.float64)


def fit(X, y, mu, sd):
    return LogisticRegression(C=C, max_iter=1000).fit((X - mu) / sd, y)


def margin(clf, X, mu, sd):
    return clf.decision_function((X - mu) / sd)  # > 0 means class 1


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


def groups_oracle(y, b):
    return y * 2 + b


def groups_hidden(X, y, mu, sd):
    """Pseudo-groups from out-of-fold correctness of a logistic probe; returns group ids and the OOF-wrong mask."""
    wrong = np.zeros(len(y), bool)
    for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(X, y):
        clf = fit(X[tr], y[tr], mu, sd)
        wrong[te] = ((margin(clf, X[te], mu, sd) > 0).astype(int) != y[te])
    return y * 2 + wrong.astype(int), wrong


def ensemble(X, y, g, mu, sd, Xo, Xt):
    sizes = np.bincount(g, minlength=4)
    m = int(sizes[sizes > 0].min())
    mo, mt = np.zeros(len(Xo)), np.zeros(len(Xo))
    for k in range(K):
        rk = np.random.default_rng(k)
        idx = np.concatenate([rk.choice(np.flatnonzero(g == q), m, replace=False) for q in range(4) if sizes[q] > 0])
        clf = fit(X[idx], y[idx], mu, sd)
        mo += margin(clf, Xo, mu, sd) / K
        mt += margin(clf, Xt, mu, sd) / K
    return mo, mt, m, sizes.tolist()


def run_cell(name, X, y, b, Xo, Xt, yte, bte, out):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    single = fit(X, y, mu, sd)
    r = {"single": metrics(margin(single, Xo, mu, sd), margin(single, Xt, mu, sd), yte, bte, np.random.default_rng(0))}
    mo, mt, m, sizes = ensemble(X, y, groups_oracle(y, b), mu, sd, Xo, Xt)
    r["oracle_ensemble"] = metrics(mo, mt, yte, bte, np.random.default_rng(0))
    r["oracle_ensemble"].update(members_per_group=m, group_sizes=sizes)
    gh, wrong = groups_hidden(X, y, mu, sd)
    mo, mt, m, sizes = ensemble(X, y, gh, mu, sd, Xo, Xt)
    r["hidden_ensemble"] = metrics(mo, mt, yte, bte, np.random.default_rng(0))
    conf = (y != b)
    r["hidden_ensemble"].update(members_per_group=m, group_sizes=sizes, pseudo_wrong=int(wrong.sum()), conflicting=int(conf.sum()),
                                recall_of_conflicting=float((wrong & conf).sum() / max(conf.sum(), 1)),
                                precision_of_wrong=float((wrong & conf).sum() / max(wrong.sum(), 1)))
    out[name] = r
    print(name, "| single wg %.3f ts %.2f | oracle wg %.3f ts %.2f | hidden wg %.3f ts %.2f (m=%d, recall %.2f)" % (
        r["single"]["worst_group"], r["single"]["shift_z"], r["oracle_ensemble"]["worst_group"], r["oracle_ensemble"]["shift_z"],
        r["hidden_ensemble"]["worst_group"], r["hidden_ensemble"]["shift_z"], m, r["hidden_ensemble"]["recall_of_conflicting"]), flush=True)
    json.dump(out, open(f"{OUT_DIR}/prototype_ensemble_v2.json", "w"), indent=1)


def subset_rows(y, b, draw):
    """Same rule and generator order as scripts/make_corr_subsets.py."""
    rng = np.random.default_rng(draw)
    rows = {}
    for tag, k in TARGETS.items():
        keep = []
        for c in (0, 1):
            keep += list(np.where((y == c) & (b == c))[0]) + list(rng.choice(np.where((y == c) & (b != c))[0], size=k, replace=False))
        rows[tag] = np.sort(np.array(keep))
    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tw = torch.load(find("no_bias_test.pt"), weights_only=False)
    Xt = flat(tw)
    out = {}
    for scen in FULL_SCENARIOS:
        te = torch.load(find(f"{scen}_test.pt"), weights_only=False)
        tr = torch.load(find(f"{scen}_train.pt"), weights_only=False)
        assert te["filenames"] == tw["filenames"]
        run_cell(f"{scen} full", flat(tr), tr["labels"].numpy(), tr["bias_labels"].numpy(), flat(te), Xt,
                 te["labels"].numpy(), te["bias_labels"].numpy(), out)
    if DRAWS:
        te = torch.load(find("near_bias_test.pt"), weights_only=False)
        tr = torch.load(find("near_bias_train.pt"), weights_only=False)
        Xall, yall, ball = flat(tr), tr["labels"].numpy(), tr["bias_labels"].numpy()
        Xo, yte, bte = flat(te), te["labels"].numpy(), te["bias_labels"].numpy()
        for d in DRAWS:
            rows = subset_rows(yall, ball, d)
            for tag in TARGETS:
                keep = rows[tag]
                ship = glob.glob(f"/kaggle/input/**/near_bias_r{tag}{'' if d == 0 else f'_d{d}'}_train.pt", recursive=True)
                if d <= 2:
                    assert ship, "shipped subset file not found for check"
                    ref = torch.load(ship[0], weights_only=False)["filenames"]
                    assert [tr["filenames"][i] for i in keep] == list(ref), f"draw {d} r{tag} differs from the shipped subset"
                run_cell(f"near_bias r{tag} d{d}", Xall[keep], yall[keep], ball[keep], Xo, Xt, yte, bte, out)


if __name__ == "__main__":
    main()
