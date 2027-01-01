"""Kaggle CPU kernel: intervals for the two 4 Dec analyses (both post hoc; CSV and prediction files only).
1. Rare-group size experiment (amendment 4 Dec 14:10): gap and accuracy per k, arm and rule, two-level bootstrap (subject draws, seeds within draw, shared
   test subjects); balanced minus base on the same draws; logistic probe: bootstrap over its 20 subject draws only.
2. Diffusion explanation audit, seeds 0 to 5 (amendment 4 Dec 11:45): partial Spearman of signed mass in E with reliance R, per seed and pooled, contrasts
   far/near, biased/control, under every covariate set of xai_far_confound.py. Pooled intervals twice: shared subject resamples (seeds averaged), and
   subjects plus seeds within each group.
Output /kaggle/working/pooled/*.csv"""
import glob
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = 1000
out = Path("/kaggle/working/pooled")
out.mkdir(parents=True, exist_ok=True)
repo = Path("/tmp/repo/scripts")
repo.mkdir(parents=True, exist_ok=True)
hits = sorted(glob.glob("/kaggle/input/**/xai_report_v10.py", recursive=True))
hits = [h for h in hits if "lcnn-xai-code" in h] or hits
shutil.copy(hits[0], repo / "xai_report_v10.py")
sys.path.insert(0, str(repo))
import xai_report_v10 as R10  # noqa: E402


def ci(a):
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


# ---------- 1. rare-group size ----------
runs, names, label, bias = {}, None, None, None
for f in sorted(glob.glob("/kaggle/input/**/near_bias_k*_d*_s*.npz", recursive=True)):
    m = re.search(r"near_bias_k(\d+)_d(\d+)_(base|balanced)_s(\d+)\.npz$", f)
    k, d, arm, s = int(m[1]), int(m[2]), m[3], int(m[4])
    z = np.load(f, allow_pickle=True)
    if names is None:
        names, label, bias = z["test_filenames"], z["test_label"], z["test_bias"]
    assert (z["test_filenames"] == names).all()
    for rule in ("best_matched_val", "last"):
        t = z[rule + "_test"]
        runs[(k, arm, rule, d, s)] = ((t[:, 1] > t[:, 0]).astype(int) == label).astype(float)
assert len(runs) == 5 * 2 * 2 * 3 * 2, len(runs)
# aligned = bias presence agrees with the class, as in the training script (checked against results.csv below)
al = (bias == label).astype(float)
res = pd.concat([pd.read_csv(f) for f in glob.glob("/kaggle/input/**/results_k*.csv", recursive=True)])
for (k, arm, rule, d, s), ok in runs.items():
    gap = 100 * (ok[al == 1].mean() - ok[al == 0].mean())
    ref = res[(res.subset == f"k{k}") & (res.arm == arm) & (res.rule == rule) & (res.draw == d) & (res.seed == s)].gap_points
    assert len(ref) == 1 and abs(ref.iloc[0] - gap) < 0.05, (k, arm, rule, d, s, gap, ref.tolist())

rng = np.random.default_rng(4)
n = len(label)
idx = rng.integers(0, n, (B, n))
W = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float)
pre = {key: (100 * ((W @ (ok * al)) / (W @ al) - (W @ (ok * (1 - al))) / (W @ (1 - al))),
             100 * (W @ ok) / n,
             100 * (ok[al == 1].mean() - ok[al == 0].mean()), 100 * ok.mean()) for key, ok in runs.items()}
rows = []
for k in (9, 20, 40, 80, 140):
    for rule in ("best_matched_val", "last"):
        dr = rng.integers(0, 3, (B, 3))
        sr = rng.integers(0, 2, (B, 3, 2))
        boot = {}
        for arm in ("base", "balanced"):
            for mi, metric in enumerate(("gap", "acc")):
                a = np.array([[pre[(k, arm, rule, d, s)][mi] for s in (0, 1)] for d in range(3)])  # (3, 2, B)
                b = np.array([np.mean([a[dr[i, j], sr[i, j, t], i] for j in range(3) for t in range(2)]) for i in range(B)])
                p = np.mean([pre[(k, arm, rule, d, s)][mi + 2] for d in range(3) for s in (0, 1)])
                boot[(arm, metric)] = (p, b)
                rows.append(dict(k=k, arm=arm, rule=rule, metric=metric, point=p, lo=ci(b)[0], hi=ci(b)[1]))
        for metric in ("gap", "acc"):
            p = boot[("balanced", metric)][0] - boot[("base", metric)][0]
            b = boot[("balanced", metric)][1] - boot[("base", metric)][1]
            rows.append(dict(k=k, arm="balanced_minus_base", rule=rule, metric=metric, point=p, lo=ci(b)[0], hi=ci(b)[1]))
r1 = pd.DataFrame(rows).round(2)
r1.to_csv(out / "rare_intervals.csv", index=False)
print(r1[r1.metric == "gap"].to_string(index=False), flush=True)
probe = pd.concat([pd.read_csv(f) for f in glob.glob("/kaggle/input/**/probe_k*.csv", recursive=True)])
rows = []
for (k, w), g in probe.groupby(["k", "weighting"]):
    for metric in ("gap_points", "acc", "worst_group"):
        v = g[metric].to_numpy()
        b = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
        rows.append(dict(k=k, weighting=w, metric=metric, point=v.mean(), lo=ci(b)[0], hi=ci(b)[1], draws=len(v)))
pd.DataFrame(rows).round(4).to_csv(out / "probe_intervals.csv", index=False)

# ---------- 2. explanation audit, six seeds ----------
MODELS = {"near_biased": ["diff_full_s0", "diff_full_s1", "full_s2", "full_s3", "full_s4", "full_s5"],
          "near_ctrl": [f"ctrl_full_s{s}" for s in range(6)],
          "far_biased": [f"far_full_s{s}" for s in range(6)],
          "far_ctrl": [f"farctrl_full_s{s}" for s in range(6)]}
COVS = {"E_total": ["E"], "E_in": ["Ein"], "E_in+E_out": ["Ein", "Eout"], "E+label+S+D": ["E", "label", "S", "D"],
        "E_in+E_out+label+S+D": ["Ein", "Eout", "label", "S", "D"]}
tabs = {}
for g in MODELS.values():
    for t in g:
        h = sorted(glob.glob(f"/kaggle/input/**/{t}_assoc.csv", recursive=True))
        h = [x for x in h if Path(x).name == f"{t}_assoc.csv"]
        assert len(h) == 1, (t, h)
        tabs[t] = pd.read_csv(h[0]).set_index("name")
common = sorted(set.intersection(*[set(d.index) for d in tabs.values()]))
tabs = {t: d.loc[common] for t, d in tabs.items()}
n = len(common)
print("common bias subjects", n, flush=True)
rng = np.random.default_rng(19)
draws = [np.arange(n)] + [rng.integers(0, n, n) for _ in range(B)]  # draw 0 = the data
seedpick = np.vstack([np.arange(6)[None].repeat(4, 0)[None], rng.integers(0, 6, (B, 4, 6))])
CON = {"C1 far biased - far control": lambda d: d["far_biased"] - d["far_ctrl"],
       "C2 near biased - near control": lambda d: d["near_biased"] - d["near_ctrl"],
       "C3 DiD (C1 - C2)": lambda d: d["far_biased"] - d["far_ctrl"] - d["near_biased"] + d["near_ctrl"],
       "C4 control far - control near": lambda d: d["far_ctrl"] - d["near_ctrl"]}


def summarise(vals, statistic):
    """vals[group] = array (6 seeds, B+1); first column is the point estimate."""
    rows = []
    groups = list(MODELS)
    sub = {g: vals[g].mean(0) for g in groups}
    two = {g: vals[g][seedpick[:, gi].T, np.arange(B + 1)].mean(0) for gi, g in enumerate(groups)}
    for name, f in list(CON.items()) + [(g, (lambda gg: lambda d: d[gg])(g)) for g in groups]:
        a, b = f(sub), f(two)
        rows.append(dict(statistic=statistic, scope="pooled", contrast=name, estimate=a[0], lo_subjects=ci(a[1:])[0], hi_subjects=ci(a[1:])[1],
                         lo_subjects_seeds=ci(b[1:])[0], hi_subjects_seeds=ci(b[1:])[1]))
    for s in range(6):
        d = {g: vals[g][s] for g in groups}
        for name, f in CON.items():
            a = f(d)
            rows.append(dict(statistic=statistic, scope=f"seed{s}", contrast=name, estimate=a[0], lo_subjects=ci(a[1:])[0], hi_subjects=ci(a[1:])[1]))
    return rows


rows = []
for cov, cols in COVS.items():
    vals = {}
    for g, tags in MODELS.items():
        v = []
        for t in tags:
            d = tabs[t]
            x, y, Z = d["native|signedmass_0.25"].to_numpy(float), d["R"].to_numpy(float), d[cols].to_numpy(float)
            v.append([R10.partial_multi(x[i], y[i], Z[i]) for i in draws])
        vals[g] = np.array(v)
    rows += summarise(vals, f"partial rho ({cov})")
    print(cov, "done", flush=True)
loc = "native|auroc_0.25"
vals = {g: np.array([[tabs[t][loc].to_numpy(float)[i].mean() for i in draws] for t in tags]) for g, tags in MODELS.items()}
rows += summarise(vals, "mean " + loc)
r2 = pd.DataFrame(rows).round(3)
r2.to_csv(out / "xai_six_seeds.csv", index=False)
print(r2[r2.scope == "pooled"].to_string(index=False), flush=True)
