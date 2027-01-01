"""F1 (plan v10, R2, R8): hardened statistics for the primary XAI metrics, on outputs/analysis/xai/*_per_subject.csv (CPU, minutes).
Per run and primary metric (declared 17 Nov, post hoc): partial Spearman with the causal reliance R controlling for (a) E only (as before),
(b) E, class label, anatomy S and disease effect D (parsed from the file name 00000_<x>_S_<s>_D_<d>_B.nii.gz), so a metric cannot win by tracking
subject-level nuisance; subject bootstrap percentile 95 percent interval (NOT BCa: stated), subject-permutation p (the metric is permuted over
subjects, 5000 draws, fixed seed), Holm over the primary family within each covariate set. The two seeds of a cell are shown side by side with
their difference, never pooled (2 seeds: estimates, not tests). Output outputs/analysis/xai_cpu/report_v10/{partial_multi.csv,report.md}.
Tests: tests/test_xai_report_v10.py."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "report_v10"
PRIMARY = {"diffusion": ["native|auroc_0.25", "native|mass_0.25", "native|signedmass_0.25"],
           "cnn": ["ig|auroc_0.25", "ig|mass_0.25", "ig|signedmass_0.25"]}
NAME = re.compile(r"_S_(-?[0-9.]+)_D_(-?[0-9.]+)_B")


def parse_name(n):
    m = NAME.search(n)
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def resid_multi(a, Z):
    A = np.c_[np.ones(len(a)), Z]
    return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]


def partial_multi(x, y, Z):
    """Partial Spearman of x and y given the columns of Z (all rank-transformed)."""
    Zr = np.column_stack([rankdata(Z[:, j]) for j in range(Z.shape[1])])
    rx, ry = rankdata(x), rankdata(y)
    a, b = resid_multi(rx, Zr), resid_multi(ry, Zr)
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def boot_and_perm(x, y, Z, B, P, rng):
    n = len(x)
    est = partial_multi(x, y, Z)
    bs = np.array([partial_multi(x[i], y[i], Z[i]) for i in (rng.integers(0, n, n) for _ in range(B))])
    pm = np.array([partial_multi(x[rng.permutation(n)], y, Z) for _ in range(P)])
    p = (1 + (np.abs(pm) >= abs(est)).sum()) / (P + 1)
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main(boot=1000, perms=5000):
    import xai_report as XR
    rng = np.random.default_rng(2)
    rows = []
    for f in sorted((ROOT / "outputs" / "analysis" / "xai").glob("*_per_subject.csv")):
        nm = f.name.replace("_per_subject.csv", "")
        if "legacy" in nm:
            continue
        fam, tag = nm.split("_", 1)
        d = pd.read_csv(f)
        d["E"] = d["name"].map(XR.energy(fam, tag))
        sd = np.array([parse_name(n) for n in d["name"]])
        d["S"], d["D"] = sd[:, 0], sd[:, 1]
        for cov_name, cols, grp in (("E", ["E"], None), ("E+label+S+D", ["E", "label", "S", "D"], None), ("E | label=0 (conflicting)", ["E"], 0),
                                    ("E | label=1 (aligned)", ["E"], 1)):
            res = []
            for m in PRIMARY[fam]:
                x = d[m].to_numpy(float)
                ok = np.isfinite(x) & d[cols].notna().all(1).to_numpy()
                if grp is not None:
                    ok &= (d["label"].to_numpy() == grp)
                Z = d.loc[ok, cols].to_numpy(float)
                e, lo, hi, p = boot_and_perm(x[ok], d["R"].to_numpy(float)[ok], Z, boot, perms, rng)
                res.append({"run": nm, "family": fam, "cell": tag.rsplit("_s", 1)[0], "seed": tag.rsplit("_s", 1)[1], "metric": m, "covariates": cov_name,
                            "n": int(ok.sum()), "partial_rho": e, "lo": lo, "hi": hi, "p_perm": p})
            adj = holm([r["p_perm"] for r in res])
            for r, a in zip(res, adj):
                r["p_holm"] = float(a); rows.append(r)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(OUT / "partial_multi.csv", index=False)
    wide = df.pivot_table(index=["family", "cell", "metric", "covariates"], columns="seed", values="partial_rho").round(2)
    wide["seed1_minus_seed0"] = (wide.get("1") - wide.get("0")).round(2)
    txt = ["# Partial Spearman with R under more covariates (post hoc primary metrics, 2 seeds: estimates, not tests)\n", "```",
           df[df.covariates.isin(["E+label+S+D", "E | label=0 (conflicting)", "E | label=1 (aligned)"])][["covariates", "run", "metric", "n", "partial_rho", "lo", "hi", "p_perm", "p_holm"]] if False else df[df.covariates == "E+label+S+D"][["run", "metric", "n", "partial_rho", "lo", "hi", "p_perm", "p_holm"]].round(3).to_string(index=False), "```\n",
           "Seeds side by side:\n```", wide.to_string(), "```"]
    (OUT / "report.md").write_text("\n".join(txt))
    print("\n".join(txt[:4])); print(wide.to_string())


if __name__ == "__main__":
    main()
