"""Complete table of the raw-volume CNN (v2) regularisation arms and draw replicates, from CSVs only (manifest + latent-CNN results.csv).
No image data, no GPU, no test-set selection: every number is the stored matched-validation-checkpoint gap on the run's own test images.
Gap = aligned minus conflicting accuracy, in points. A run is 'collapsed' (did not learn) if own-test accuracy < 0.60; an 'escape' is gap < T and
accuracy >= 0.80 (the adequacy rule of analysis-plan amendment 22 Nov). Tests: exact permutation / Fisher on the seeds as units (n is tiny).
Usage: .venv/bin/python scripts/cnn_arms_table.py   Output: outputs/analysis/cnn_arms/ (csv, md, tex, typ)."""
import glob
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / "outputs" / "analysis" / "cnn_arms"
OUT.mkdir(parents=True, exist_ok=True)
ARM = {"v2": "base", "v2-dropout": "dropout", "v2-aug": "aug", "v2-stab": "stab (stale BN, superseded)", "v2-stab-bnfix": "stab",
       "v2-all": "all (stale BN, superseded)", "v2-all-bnfix": "all", "v2-augdrop": "augdrop", "v2-augstab-bnfix": "augstab",
       "v2-dropstab-bnfix": "dropstab"}
ORDER = ["base", "dropout", "aug", "stab", "all", "augdrop", "augstab", "dropstab", "stab (stale BN, superseded)", "all (stale BN, superseded)"]
T_ESC, ACC_MIN, ACC_COLLAPSE = 20.0, 0.80, 0.60
BASE_MIN = 75.2  # lowest of the 8 base runs at r0.95 (draws 0-2); runs below it AND not collapsed count as "below every base run"


def load():
    m = pd.read_csv("outputs/manifest.csv")
    m = m[(m.family == "cnn") & (m.usable == "yes") & m.protocol.isin(ARM)].copy()
    m["arm"] = m.protocol.map(ARM)
    m["gap_pts"] = 100 * m.gap
    m["acc"] = 100 * m.acc_all
    m["seed"] = m.train_seed.astype(int)
    return m[["run", "account_label", "scenario", "subset", "draw", "arm", "seed", "gap_pts", "acc"]].sort_values(["scenario", "subset", "draw", "arm", "seed"])


def r1(x):
    """round half up to 1 decimal (the manifest stores 4 decimals; the papers round half up)"""
    return np.floor(np.asarray(x) * 10 + 0.5 + 1e-7) / 10


def flags(g, a):
    return pd.DataFrame({"collapsed": a < 100 * ACC_COLLAPSE, "esc20": (g < 20) & (a >= 100 * ACC_MIN),
                         "esc30": (g < 30) & (a >= 100 * ACC_MIN), "low20_any": g < 20})


def summ(df):
    g, a = df.gap_pts.values, df.acc.values
    f = flags(g, a)
    return dict(n=len(g), per_seed=", ".join(f"{x:+.1f}" for x in r1(g)), seeds=",".join(str(s) for s in df.seed), mean=g.mean(), sd=g.std(ddof=1) if len(g) > 1 else np.nan,
                mn=float(r1(g.min())), mx=float(r1(g.max())), acc=a.mean(), n_collapsed=int(f.collapsed.sum()), n_esc20=int(f.esc20.sum()), n_esc30=int(f.esc30.sum()), n_below_base_min=int(((g < BASE_MIN) & (a >= 100 * ACC_COLLAPSE)).sum()))


def perm_two_sample(x, y, stat, alt="less", cap=300000):
    """Exact permutation p for stat(x)-stat(y) (x = arm, y = base); alt less: arm lower."""
    z = np.concatenate([x, y])
    n, N = len(x), len(z)
    obs = stat(x) - stat(y)
    combos = itertools.combinations(range(N), n)
    d = []
    for k, c in enumerate(combos):
        if k >= cap:
            return np.nan
        idx = np.zeros(N, bool)
        idx[list(c)] = True
        d.append(stat(z[idx]) - stat(z[~idx]))
    d = np.array(d)
    if alt == "less":
        return (d <= obs + 1e-9).mean()
    return (np.abs(d) >= abs(obs) - 1e-9).mean()


def main():
    m = load()
    m.to_csv(OUT / "cnn_arms_per_seed.csv", index=False)
    r95 = m[(m.scenario == "near_bias") & (m.subset == "r0.95")]
    base_d0 = r95[(r95.arm == "base") & (r95.draw == 0)]
    base_all = r95[r95.arm == "base"]
    rows = []
    for arm in ORDER:
        d = r95[(r95.arm == arm) & (r95.draw == 0)]
        if len(d):
            rows.append(dict(arm=arm, draw="0", **summ(d)))
        if arm == "base":
            for dr in (1, 2):
                dd = r95[(r95.arm == "base") & (r95.draw == dr)]
                rows.append(dict(arm="base", draw=str(dr), **summ(dd)))
            rows.append(dict(arm="base", draw="0-2 pooled", **summ(base_all)))
    T1 = pd.DataFrame(rows)
    T1.to_csv(OUT / "table_arms_r095_d0.csv", index=False)

    # tests vs base (matched cell r0.95 draw 0, seeds 0-3 = reference n=4; secondary reference = base pooled over draws, n=8)
    tests = []
    primary = ["dropout", "aug", "stab", "all", "augdrop", "augstab", "dropstab"]
    for arm in primary:
        d = r95[(r95.arm == arm) & (r95.draw == 0)]
        x = d.gap_pts.values
        fx = flags(d.gap_pts.values, d.acc.values)
        for refname, ref in (("base d0 (n=4)", base_d0), ("base d0-2 (n=8)", base_all)):
            y = ref.gap_pts.values
            fy = flags(ref.gap_pts.values, ref.acc.values)
            for thr, amin in ((20, 80), (30, 80), (20, 0)):
                ex = int(((x < thr) & (d.acc.values >= amin)).sum())
                ey = int(((y < thr) & (ref.acc.values >= amin)).sum())
                p = stats.fisher_exact([[ex, len(x) - ex], [ey, len(y) - ey]], alternative="greater")[1]
                lab = f"gap<{thr} and acc>=80" if amin else f"gap<{thr}, collapsed runs count"
                tests.append(dict(arm=arm, reference=refname, test=f"Fisher exact, escape fraction ({lab}), arm greater", n_arm=len(x), n_ref=len(y),
                                  arm_stat=f"{ex}/{len(x)}", ref_stat=f"{ey}/{len(y)}", p=p))
            tests.append(dict(arm=arm, reference=refname, test="exact permutation, difference in mean gap (arm lower)", n_arm=len(x), n_ref=len(y),
                              arm_stat=f"{x.mean():+.1f}", ref_stat=f"{y.mean():+.1f}", p=perm_two_sample(x, y, np.mean, "less")))
            tests.append(dict(arm=arm, reference=refname, test="exact permutation, difference in SD of gap (two-sided; large SD = bimodality)", n_arm=len(x), n_ref=len(y),
                              arm_stat=f"{x.std(ddof=1):.1f}", ref_stat=f"{y.std(ddof=1):.1f}", p=perm_two_sample(x, y, lambda v: v.std(ddof=1), "two")))
    # exploratory pooled family: arms with two or more regularisers and `all` (selected AFTER seeing the escapes: post hoc)
    pool_arms = ["all", "augdrop", "augstab"]
    pl = r95[r95.arm.isin(pool_arms) & (r95.draw == 0)]
    x = pl.gap_pts.values
    for refname, ref in (("base d0 (n=4)", base_d0), ("base d0-2 (n=8)", base_all)):
        y = ref.gap_pts.values
        ex, ey = int(((x < 20) & (pl.acc.values >= 80)).sum()), int(((y < 20) & (ref.acc.values >= 80)).sum())
        tests.append(dict(arm="POOLED all+augdrop+augstab (post hoc)", reference=refname, test="Fisher exact, escape fraction (gap<20 and acc>=80), arm greater", n_arm=len(x), n_ref=len(y),
                          arm_stat=f"{ex}/{len(x)}", ref_stat=f"{ey}/{len(y)}", p=stats.fisher_exact([[ex, len(x) - ex], [ey, len(y) - ey]], alternative="greater")[1]))
        tests.append(dict(arm="POOLED all+augdrop+augstab (post hoc)", reference=refname, test="exact permutation, difference in mean gap (arm lower)", n_arm=len(x), n_ref=len(y),
                          arm_stat=f"{x.mean():+.1f}", ref_stat=f"{y.mean():+.1f}", p=perm_two_sample(x, y, np.mean, "less")))
    # post-hoc hypothesis for NEW runs: multi-regulariser arms that contain augmentation (all, augdrop, augstab) vs everything without it (base d0-2, dropout, stab, dropstab)
    noaug = pd.concat([base_all, r95[r95.arm.isin(["dropout", "stab", "dropstab"]) & (r95.draw == 0)]])
    for lab, thr, amin in (("gap<20, collapsed runs count", 20, 0), ("gap<20 and acc>=80", 20, 80)):
        ex, ey = int(((x < thr) & (pl.acc.values >= amin)).sum()), int(((noaug.gap_pts.values < thr) & (noaug.acc.values >= amin)).sum())
        tests.append(dict(arm="POST HOC: all+augdrop+augstab (aug inside)", reference="no-aug runs: base d0-2, dropout, stab, dropstab", test=f"Fisher exact, escape fraction ({lab}), arm greater",
                          n_arm=len(x), n_ref=len(noaug), arm_stat=f"{ex}/{len(x)}", ref_stat=f"{ey}/{len(noaug)}", p=stats.fisher_exact([[ex, len(x) - ex], [ey, len(noaug) - ey]], alternative="greater")[1]))
    TT = pd.DataFrame(tests)
    TT["p_holm_over_7_arms"] = np.nan
    for (test, ref), g in TT[TT.arm.isin(primary)].groupby(["test", "reference"]):
        order = g.p.sort_values().index
        pv = g.p.loc[order].values
        adj = np.minimum(1, np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv))
        TT.loc[order, "p_holm_over_7_arms"] = adj
    TT.to_csv(OUT / "tests_vs_base.csv", index=False)

    # all cells: base arm per-seed (near full, far, r0.80, r0.95) and no-bias controls
    cells = []
    for (sc, sub), g in m[m.arm == "base"].groupby(["scenario", "subset"]):
        for dr, gg in g.groupby("draw"):
            cells.append(dict(scenario=sc, subset=sub, draw=dr, arm="base", **summ(gg)))
    for arm in ORDER:
        for (sc, sub), g in m[(m.scenario == "no_bias") & (m.arm == arm)].groupby(["scenario", "subset"]):
            if arm != "base":
                cells.append(dict(scenario=sc, subset=sub, draw=0, arm=arm, **summ(g)))
    T2 = pd.DataFrame(cells)
    T2.to_csv(OUT / "table_cells_base_and_controls.csv", index=False)

    # variance decomposition at r0.80 and r0.95 (base arm): within-draw (seed) vs between-draw, unbalanced one-way random effects (ANOVA method) + permutation F
    vc = []
    for sub in ("r0.80", "r0.95"):
        g = m[(m.arm == "base") & (m.scenario == "near_bias") & (m.subset == sub)]
        groups = [gg.gap_pts.values for _, gg in g.groupby("draw")]
        k, N = len(groups), sum(len(x) for x in groups)
        grand = np.concatenate(groups).mean()
        ssb = sum(len(x) * (x.mean() - grand) ** 2 for x in groups)
        ssw = sum(((x - x.mean()) ** 2).sum() for x in groups)
        msb, msw = ssb / (k - 1), ssw / (N - k)
        n0 = (N - sum(len(x) ** 2 for x in groups) / N) / (k - 1)
        s2_draw = max(0.0, (msb - msw) / n0)
        F = msb / msw
        rng = np.random.default_rng(0)
        z = g.gap_pts.values.copy()
        sizes = [len(x) for x in groups]
        cnt = 0
        for _ in range(20000):
            p = rng.permutation(z)
            parts = np.split(p, np.cumsum(sizes)[:-1])
            gm = p.mean()
            b = sum(len(x) * (x.mean() - gm) ** 2 for x in parts) / (k - 1)
            w = sum(((x - x.mean()) ** 2).sum() for x in parts) / (N - k)
            cnt += (b / w) >= F - 1e-12
        vc.append(dict(cell=f"near_bias {sub}", draws=k, runs=N, seeds_per_draw="/".join(map(str, sizes)),
                       draw_means=", ".join(f"{float(r1(x.mean())):+.1f}" for x in groups), sd_within_draw_seed=np.sqrt(msw), sd_between_draw=np.sqrt(s2_draw),
                       draw_share_of_variance=s2_draw / (s2_draw + msw), range_draw_means=max(x.mean() for x in groups) - min(x.mean() for x in groups), F=F, p_perm_F=(cnt + 1) / 20001, sd_all_runs=z.std(ddof=1), range_all=f"{z.min():+.1f} to {z.max():+.1f}"))
    VC = pd.DataFrame(vc)
    VC.to_csv(OUT / "variance_decomposition_draws.csv", index=False)

    # latent CNN arms (5 seeds each, matched-val)
    L = []
    for f in glob.glob("outputs/kaggle/*/lcnn2-*/outputs/latent_cnn_arms/results.csv") + glob.glob("outputs/kaggle/*/latent-cnn-arms/outputs/latent_cnn_arms/results.csv"):
        L.append(pd.read_csv(f).assign(src=f.split("/")[3]))
    L = pd.concat(L)
    L = L[(L.rule == "best_matched_val")]
    rows = []
    for (sc, arm), g in L.groupby(["scenario", "arm"]):
        g = g.sort_values("seed")
        rows.append(dict(scenario=sc, arm=arm, n=len(g), per_seed=", ".join(f"{x:+.1f}" for x in r1(g.gap_points.values)), mean=g.gap_points.mean(), mn=float(r1(g.gap_points.min())), mx=float(r1(g.gap_points.max())),
                         acc=100 * g.acc_all.mean(), n_below20=int((g.gap_points < 20).sum()), src=g.src.iloc[0]))
    LT = pd.DataFrame(rows).sort_values(["scenario", "arm"])
    LT.to_csv(OUT / "latent_cnn_arms_table.csv", index=False)

    write_text(T1, T2, TT, VC, LT, m)
    plot(r95, LT)
    print((OUT / "cnn_arms_table.md").read_text())


def f1(x):
    return "" if pd.isna(x) else f"{x:+.1f}"


def pfmt(p):
    return "n/a" if pd.isna(p) else (f"{p:.3f}" if p >= 0.001 else "<0.001")


def write_text(T1, T2, TT, VC, LT, m):
    md = ["# Raw-volume CNN (v2): regularisation arms and draw replicates", "",
          "Gap = aligned minus conflicting accuracy (points), matched-validation checkpoint rule, own test images, one trained network per seed. "
          "Escape = gap < 20 with accuracy >= 80; collapsed = accuracy < 60 (did not learn, gap near 0 is not an escape). Source: outputs/manifest.csv (usable v2 rows), "
          "script scripts/cnn_arms_table.py. Seeds are the unit; n is 2 to 4 per arm, so intervals are not given for arm means (range and SD instead).", "",
          "## Table 1. near_bias r0.95, arms (draw 0 unless stated)", "",
          "| arm | draw | n | seeds | per-seed gap | mean | SD | min..max | accuracy | collapsed | escapes (gap<20, acc>=80) | below every base run, learned |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T1.itertuples():
        md.append(f"| {r.arm} | {r.draw} | {r.n} | {r.seeds} | {r.per_seed} | {r.mean:+.1f} | {r.sd:.1f} | {r.mn:+.1f}..{r.mx:+.1f} | {r.acc:.1f} | {r.n_collapsed} | {r.n_esc20} | {r.n_below_base_min} |")
    md += ["", "## Table 2. Base arm in every cell and the no-bias controls", "",
           "| scenario | subset | draw | arm | n | seeds | per-seed gap | mean | SD | min..max | accuracy |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T2.itertuples():
        md.append(f"| {r.scenario} | {r.subset} | {r.draw} | {r.arm} | {r.n} | {r.seeds} | {r.per_seed} | {r.mean:+.1f} | {r.sd:.1f} | {r.mn:+.1f}..{r.mx:+.1f} | {r.acc:.1f} |")
    md += ["", "## Table 3. Tests against base (seeds as units, exact; NOT corrected unless the Holm column says so)", "",
           "| arm | reference | test | arm | ref | p | p Holm (7 arms) |", "|---|---|---|---|---|---|---|"]
    for r in TT.itertuples():
        md.append(f"| {r.arm} | {r.reference} | {r.test} | {r.arm_stat} | {r.ref_stat} | {pfmt(r.p)} | {pfmt(r.p_holm_over_7_arms)} |")
    md += ["", "## Table 4. Draw versus seed variance, base arm (unbalanced one-way ANOVA components, small n)", "",
           "| cell | draws | runs | seeds per draw | draw means | SD within draw (seed) | SD between draws | draw share of variance | range of draw means | permutation p (F) | SD all runs | range |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in VC.itertuples():
        md.append(f"| {r.cell} | {r.draws} | {r.runs} | {r.seeds_per_draw} | {r.draw_means} | {r.sd_within_draw_seed:.1f} | {r.sd_between_draw:.1f} | {r.draw_share_of_variance:.2f} | {r.range_draw_means:.1f} | {pfmt(r.p_perm_F)} | {r.sd_all_runs:.1f} | {r.range_all} |")
    md += ["", "## Table 5. Latent-input CNN arms (5 seeds, r0.95 draw 0 and matched no_bias n740 control)", "",
           "| scenario | arm | n | per-seed gap | mean | min..max | accuracy | seeds with gap < 20 |", "|---|---|---|---|---|---|---|---|"]
    for r in LT.itertuples():
        md.append(f"| {r.scenario} | {r.arm} | {r.n} | {r.per_seed} | {r.mean:+.1f} | {r.mn:+.1f}..{r.mx:+.1f} | {r.acc:.1f} | {r.n_below20} |")
    (OUT / "cnn_arms_table.md").write_text("\n".join(md) + "\n")

    # LaTeX and typst: Table 1 only (paper-ready), compact
    keep = T1[T1.draw.isin(["0", "0-2 pooled"])]
    tex = ["\\begin{tabular}{lrlrrrr}", "\\hline", "arm & $n$ & per-seed gap & mean & range & acc. & escapes \\\\", "\\hline"]
    typ = ["#table(columns: 7, align: (left, right, left, right, right, right, right),", "  table.header[arm][n][per-seed gap][mean][range][acc.][escapes],"]
    for r in keep.itertuples():
        nm = r.arm if r.draw == "0" else "base, draws 0-2"
        tex.append(f"{nm.replace('_', ' ')} & {r.n} & {r.per_seed.replace('+', '$+$').replace('-', '$-$')} & {r.mean:+.1f} & {r.mn:+.1f}..{r.mx:+.1f} & {r.acc:.1f} & {r.n_esc20}/{r.n} \\\\")
        typ.append(f"  [{nm}], [{r.n}], [{r.per_seed}], [{r.mean:+.1f}], [{r.mn:+.1f}..{r.mx:+.1f}], [{r.acc:.1f}], [{r.n_esc20}/{r.n}],")
    tex += ["\\hline", "\\end{tabular}"]
    typ.append(")")
    (OUT / "table_arms_r095_d0.tex").write_text("\n".join(tex) + "\n")
    (OUT / "table_arms_r095_d0.typ").write_text("\n".join(typ) + "\n")


def plot(r95, LT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ["base", "dropout", "aug", "stab", "all", "augdrop", "augstab", "dropstab"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rng = np.random.default_rng(1)
    for i, a in enumerate(arms):
        d = r95[(r95.arm == a)]
        if a == "base":
            d = d[d.draw == 0]
        x = i + rng.uniform(-0.12, 0.12, len(d))
        col = np.where(d.acc.values < 60, "#b2182b", np.where(d.gap_pts.values < 20, "#2166ac", "#555555"))
        ax.scatter(x, d.gap_pts, c=col, s=34, zorder=3)
        ax.hlines(d.gap_pts.mean(), i - 0.25, i + 0.25, color="k", lw=1.2)
    b = r95[r95.arm == "base"]
    ax.axhspan(b.gap_pts.min(), b.gap_pts.max(), color="#bbbbbb", alpha=0.3, zorder=1, label="range of 8 base runs (draws 0-2)")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([f"{a}\n(n={int(((r95.arm == a) & ((r95.draw == 0) | (a != 'base'))).sum())})" if a != 'base' else "base\n(d0, n=4)" for a in arms], fontsize=8)
    ax.set_ylabel("gap, points (aligned minus conflicting)")
    ax.set_title("Raw CNN, near_bias r0.95 draw 0: one dot per seed (red = did not learn, blue = gap < 20)", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_cnn_arms_r095.png", dpi=200)
    fig.savefig(OUT / "fig_cnn_arms_r095.pdf")


if __name__ == "__main__":
    main()
