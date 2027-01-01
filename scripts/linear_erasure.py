"""H2-lite (plan v10, R1): does erasing the linear bias subspace from the frozen latents remove the shortcut of a linear learner? CPU, minutes.
Fit rule (R1): the bias subspace is estimated on TRAIN only from twin deltas (near_bias_train latent minus the no_bias_train latent of the same file name,
bias_label 1 subjects), top-k right singular vectors of the (uncentered) delta matrix, k in {1, 2, 4, 8}; controls: (a) a random orthonormal subspace of the same
rank, (b) the top-k subspace of the difference between two disjoint random halves of no_bias_train (no bias, matched noise level). The same projection is applied to
train and test latents, then the Gate 1b probe (standardised, L2 logistic, C = 0.01) is re-fit on projected TRAIN only and evaluated on projected near_bias TEST:
accuracy, gap aligned minus conflicting (points), twin shift (unit free). Cells: near_bias full and r0.95 d0 training sets. The diffusion model is NOT rescored
here (needs the UNet over 499 subjects: GPU job G3, only if this shows an effect); no diffusion erasure number is reported from this script.
Output outputs/analysis/xai_cpu/erasure/{erasure.csv,summary.md}. Tests: tests/test_linear_erasure.py."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "erasure"
L, S = ROOT / "data" / "latents", ROOT / "data" / "latents_subsets"
KS = (1, 2, 4, 8)


def top_subspace(D, k):
    """Orthonormal basis (k, d) of the top-k right singular vectors of D (n, d), uncentered."""
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    return vt[:k]


def random_subspace(d, k, rng):
    q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return q.T


def project_out(X, V):
    return X - (X @ V.T) @ V


def main():
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    def load(p):
        d = torch.load(p, weights_only=False)
        return d["latents"].float().reshape(len(d["latents"]), -1).numpy(), [str(x) for x in d["filenames"]], d

    Xn, fn, dn = load(L / "near_bias_train.pt")
    Xc, fc, _ = load(L / "no_bias_train.pt")
    pos = {n: i for i, n in enumerate(fc)}
    bt = np.asarray(dn["bias_labels"].tolist()).astype(int)
    rows_b = [i for i in range(len(fn)) if bt[i] == 1]
    delta = Xn[rows_b] - Xc[[pos[fn[i]] for i in rows_b]]
    perm = rng.permutation(len(Xc)); h = len(perm) // 2
    noise_delta = Xc[perm[:h]][: min(h, len(delta))] - Xc[perm[h:2 * h]][: min(h, len(delta))]
    Xo, _, te = load(L / "near_bias_test.pt"); Xp, _, _ = load(L / "no_bias_test.pt")
    y = np.asarray(te["labels"].tolist()).astype(int); b = np.asarray(te["bias_labels"].tolist()).astype(int); al = y == b
    rows = []
    for cell, path in (("near_bias full", L / "near_bias_train.pt"), ("near_bias r0.95 d0", S / "near_bias_r0.95_train.pt")):
        Xt, _, dt = load(path)
        yt = np.asarray(dt["labels"].tolist()).astype(int)
        for k in (0,) + KS:
            for kind in (("none",) if k == 0 else ("bias_subspace", "random_subspace", "noise_subspace")):
                if k == 0:
                    V = None
                else:
                    V = {"bias_subspace": lambda: top_subspace(delta, k), "random_subspace": lambda: random_subspace(Xt.shape[1], k, rng),
                         "noise_subspace": lambda: top_subspace(noise_delta, k)}[kind]()
                f = (lambda X: X) if V is None else (lambda X: project_out(X, V))
                sc = StandardScaler().fit(f(Xt))
                clf = LogisticRegression(C=0.01, max_iter=300).fit(sc.transform(f(Xt)), yt)
                mo, mp = clf.decision_function(sc.transform(f(Xo))), clf.decision_function(sc.transform(f(Xp)))
                pred = (mo > 0).astype(int); corr = (pred == y)
                sd = np.std(mp[b == 1])
                r = {"train_cell": cell, "k": k, "subspace": kind, "acc": float(corr.mean()), "gap_points": 100 * float(corr[al].mean() - corr[~al].mean()),
                     "twin_shift_z": float(np.mean(mo[b == 1] - mp[b == 1]) / sd) if sd > 0 else np.nan}
                rows.append(r); print(r, flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "erasure.csv", index=False)
    (OUT / "summary.md").write_text("# Linear erasure of the bias subspace (fit on train twins), linear probe re-fit on projected train\n\n```\n" + df.round(3).to_string(index=False) + "\n```\n")


if __name__ == "__main__":
    main()
