"""T3 (plan v10): Monte-Carlo convergence and reliability ceiling of the diffusion score, from the saved per-pair errors (CPU, seconds).
Inputs: outputs/kaggle/*/xai2-s*/outputs/xai_diff_*/diffusion_maps.npz (err_own, err_paired: (N, 64 pairs, 2 classes), t, labels, bias).
margin = mean over pairs of (e_class0 - e_class1) (positive = class 1), R = margin(own) - margin(paired) for bias subjects.
 1. Convergence: use P in {8,16,32,64} pairs (200 random subsets that keep t-stratification: positions are drawn from equal-count t strata),
    report mean and SD over subsets of the accuracy gap (aligned minus conflicting, own images, all subjects) and of the mean R.
 2. Reliability of R: split the 64 pairs into two t-stratified halves (sort by t, random assignment inside each consecutive pair of the
    ordering), correlate R_half1 with R_half2 over bias subjects (Pearson and Spearman), Spearman-Brown corrected to the full 64 pairs,
    median of 200 splits. Ceiling for any metric correlated with R: sqrt(reliability); the observed partial rho is also reported as a fraction
    of that ceiling in xai_report (attenuation correction is standard psychometrics, no XAI citation: UNVERIFIED as a cited source).
Output: outputs/analysis/xai_cpu/mc/{convergence.csv,reliability.csv,summary.md}. Tests: tests/test_mc_convergence.py."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "mc"


def strata_subset(t, p, rng):
    """Indices of p pairs, one random pair from each of p equal-count strata of sorted t."""
    order = np.argsort(t)
    groups = np.array_split(order, p)
    return np.array([rng.choice(g) for g in groups])


def stratified_halves(t, rng):
    order = np.argsort(t)
    a, b = [], []
    for i in range(0, len(order) - 1, 2):
        pair = order[i:i + 2]
        rng.shuffle(pair)
        a.append(pair[0]); b.append(pair[1])
    return np.array(a), np.array(b)


def spearman_brown(r):
    return 2 * r / (1 + r) if r > -1 else np.nan


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def margins(err, idx):
    return (err[:, idx, 0] - err[:, idx, 1]).mean(1)


def analyse(path, n_rep=200, seed=0):
    d = np.load(path, allow_pickle=True)
    eo, ep, t = d["err_own"].astype(np.float64), d["err_paired"].astype(np.float64), d["t"]
    lab, bias = d["labels"], d["bias"]
    bi = bias == 1
    al = (lab == bias)  # aligned subjects: class equals bias label (test.csv convention in this project)
    rng = np.random.default_rng(seed)
    conv, rel = [], []
    for p in (8, 16, 32, 64):
        gaps, rm = [], []
        for _ in range(n_rep if p < 64 else 1):
            idx = strata_subset(t, p, rng)
            m = margins(eo, idx)
            correct = ((m > 0).astype(int) == lab)
            gaps.append(correct[al].mean() - correct[~al].mean())
            rm.append((m[bi] - margins(ep, idx)[bi]).mean())
        conv.append({"pairs": p, "gap_mean": float(np.mean(gaps)), "gap_sd": float(np.std(gaps)), "R_mean": float(np.mean(rm)), "R_sd": float(np.std(rm))})
    rs, sp = [], []
    for _ in range(n_rep):
        a, b = stratified_halves(t, rng)
        Ra = (margins(eo, a) - margins(ep, a))[bi]
        Rb = (margins(eo, b) - margins(ep, b))[bi]
        rs.append(pearson(Ra, Rb))
        ra, rb = rankdata(Ra), rankdata(Rb)
        sp.append(pearson(ra, rb))
    r = float(np.median(rs)); rho = float(np.median(sp))
    rel = {"split_half_pearson": r, "reliability_pearson_SB": spearman_brown(r), "split_half_spearman": rho, "reliability_spearman_SB": spearman_brown(rho),
           "ceiling_sqrt_rel_spearman": float(np.sqrt(max(spearman_brown(rho), 0)))}
    return pd.DataFrame(conv), rel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cs, rs = [], []
    for f in sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai2-s*" / "outputs" / "xai_diff_*" / "diffusion_maps.npz"))):
        name = Path(f).parent.name.replace("xai_", "")
        c, r = analyse(f)
        c.insert(0, "run", name); cs.append(c)
        rs.append({"run": name, **r})
        print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    c = pd.concat(cs); r = pd.DataFrame(rs)
    c.round(5).to_csv(OUT / "convergence.csv", index=False)
    r.round(4).to_csv(OUT / "reliability.csv", index=False)
    (OUT / "summary.md").write_text("# Monte-Carlo convergence and reliability of the diffusion score\n\n```\n" + c.round(4).to_string(index=False)
                                    + "\n\n" + r.round(3).to_string(index=False) + "\n```\n")


if __name__ == "__main__":
    main()
