"""XAI confound check and report (CPU, reads outputs/analysis/xai/*_per_subject.csv written by scripts/xai_metrics.py and the
bias energy in the raw map files). Added 17 Nov after the first read showed that causal reliance R tracks each subject's total bias
size E (Spearman 0.86 to 0.88 for diffusion), so a metric can agree with R only because it tracks E.
Outputs outputs/analysis/xai/xai_report.md and xai_partial.csv:
 1. partial Spearman of each metric with R given E (rank residuals), subject bootstrap 95 percent interval, two-sided bootstrap p;
    Holm over the 3 declared primary metrics per run (analysis-plan amendment 17 Nov): auroc_0.25, mass_0.25, signedmass_0.25
    (diffusion: native, CNN: ig); every other metric is secondary and reported without a claim.
 2. like-for-like comparison: the diffusion runs restricted to the subjects the CNN maps cover.
 3. R by aligned and conflicting subjects, and R vs E.
Usage: .venv/bin/python scripts/xai_report.py [--boot 1000]"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
XAI = ROOT / "outputs" / "analysis" / "xai"
PRIMARY = {"diffusion": ["native|auroc_0.25", "native|mass_0.25", "native|signedmass_0.25"],
           "cnn": ["ig|auroc_0.25", "ig|mass_0.25", "ig|signedmass_0.25"]}


def resid(a, b):
    A = np.c_[np.ones_like(b), b]
    return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]


def partial_rho(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    return float(np.corrcoef(resid(rx, rz), resid(ry, rz))[0, 1])


def boot_partial(x, y, z, B, rng):
    n = len(x)
    est = partial_rho(x, y, z)
    bs = np.array([partial_rho(x[i], y[i], z[i]) for i in (rng.integers(0, n, n) for _ in range(B))])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return est, *np.percentile(bs, [2.5, 97.5]), max(p, 1 / B)


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def energy(fam, tag):
    f = sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai2-s*" / "outputs" / f"xai_{tag}" / ("diffusion_maps.npz" if fam == "diffusion" else "cnn_maps.npz"))))[0]
    z = np.load(f, allow_pickle=True)
    names = [str(n) for n in z["names"]]
    e = z["bias_energy"].reshape(len(names), -1).sum(1)
    return dict(zip(names, e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    tables, rows, md = {}, [], []
    for f in sorted(XAI.glob("*_per_subject.csv")):
        nm = f.name.replace("_per_subject.csv", "")
        if "legacy" in nm:
            continue
        fam, tag = nm.split("_", 1)
        d = pd.read_csv(f)
        E = energy(fam, tag)
        d["E"] = d["name"].map(E)
        tables[nm] = d
    md.append("# XAI confound check and report (17 Nov, CPU)\n")
    md.append("R = causal reliance (score own minus score of the paired no_bias image), E = total exact bias energy of the subject. "
              "Partial Spearman = metric vs R controlling for E (rank residuals), 95% subject bootstrap, Holm over the 3 primary "
              "metrics per run (declared 17 Nov after a first 2-seed look, so post hoc). Secondary metrics: no claim.\n")
    md.append("## R vs E and R by group\n")
    md.append("| run | n | Spearman(R,E) | R aligned | R conflicting |\n|---|---|---|---|---|")
    for nm, d in tables.items():
        md.append(f"| {nm} | {len(d)} | {spearmanr(d['R'], d['E'])[0]:.2f} | {d[d.aligned == 1].R.mean():.4g} | {d[d.aligned == 0].R.mean():.4g} |")
    md.append("\n## Partial Spearman of the primary metrics (given E)\n")
    md.append("| run | metric | raw rho | partial rho [95% CI] | p (Holm) |\n|---|---|---|---|---|")
    for nm, d in tables.items():
        fam = nm.split("_", 1)[0]
        res = []
        for m in PRIMARY[fam]:
            x = d[m].to_numpy(float)
            ok = np.isfinite(x)
            est, lo, hi, p = boot_partial(x[ok], d["R"].to_numpy()[ok], d["E"].to_numpy()[ok], a.boot, rng)
            res.append((m, spearmanr(x[ok], d["R"].to_numpy()[ok])[0], est, lo, hi, p))
        adj = holm([r[5] for r in res])
        for r, pa in zip(res, adj):
            md.append(f"| {nm} | {r[0]} | {r[1]:.2f} | {r[2]:.2f} [{r[3]:.2f}, {r[4]:.2f}] | {pa:.3f} |")
            rows.append({"run": nm, "metric": r[0], "raw_rho": r[1], "partial_rho": r[2], "lo": r[3], "hi": r[4], "p_holm": pa})
    md.append("\n## Like-for-like: diffusion restricted to the subjects the CNN maps cover (same tag, same seed)\n")
    md.append("| cell, seed | n | diffusion native signed mass partial rho | CNN IG signed mass partial rho |\n|---|---|---|---|")
    for nm, d in tables.items():
        if not nm.startswith("cnn_"):
            continue
        dn = tables.get("diffusion_" + nm[4:].replace("cnn_", "diff_", 1))  # cnn_cnn_full_s0 -> diffusion_diff_full_s0
        if dn is None:
            md.append(f"| {nm[4:]} | no matching diffusion run | | |")
            continue
        sub = dn[dn["name"].isin(d["name"])]
        m1, m2 = "native|signedmass_0.25", "ig|signedmass_0.25"
        sub = sub[np.isfinite(sub[m1])]
        d2 = d[np.isfinite(d[m2])]
        r1 = boot_partial(sub[m1].to_numpy(float), sub["R"].to_numpy(), sub["E"].to_numpy(), a.boot, rng)
        r2 = boot_partial(d2[m2].to_numpy(float), d2["R"].to_numpy(), d2["E"].to_numpy(), a.boot, rng)
        md.append(f"| {nm[4:]} | {len(sub)} | {r1[0]:.2f} [{r1[1]:.2f}, {r1[2]:.2f}] | {r2[0]:.2f} [{r2[1]:.2f}, {r2[2]:.2f}] |")
    (XAI / "xai_report.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).round(4).to_csv(XAI / "xai_partial.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
