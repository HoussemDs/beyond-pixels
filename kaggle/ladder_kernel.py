"""Label-budget ladder (analysis-plan amendment 3 Dec): gap, twin shift, accuracy for CNN and diffusion at each level.

Two modes. `--collect` (on the repository, CSV reading only) writes data/ladder_inputs/ladder.csv.gz from the manifest
and the refit prediction files. Without it (Kaggle CPU kernel) the table is read from /kaggle/input and the two-level
bootstrap of scripts/two_level_bootstrap.py is applied: one multinomial draw of test subjects shared by every statistic,
then draws of a cell resampled with replacement, then seeds within each chosen draw. Percentile 95% intervals. Twin
shift is divided by the unweighted SD of the twin margins of that run. With 2 to 6 runs per cell the run level is coarse."""
import glob
import gzip
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

B = 5000
SEED_W = 20261112
KEY = ["family", "level", "scenario", "subset", "draw", "seed"]
PAIRS = [("plain", "plain"), ("refit", "refit1a"), ("refit", "refit1b"), ("refit_unbalanced", "refit1a_unbalanced"),
         ("refit_unbalanced", "refit1b_unbalanced"), ("balanced", "balanced"),
         ("plain", "plain_all"), ("balanced_last", "balanced"), ("balanced_valloss", "balanced"),
         ("balancedaug", "balanced"), ("balancedaug_last", "balanced"), ("balancedaug_valloss", "balanced"),
         ("balancedaugfull", "balanced"), ("balancedaugfull_last", "balanced"), ("balancedaugfull_valloss", "balanced")]  # (CNN level, diffusion level)


def parts_first(parts, scenario):
    t = next(x for x in parts if x.scenario.iloc[0] == scenario and x.image_set.iloc[0] == "own")
    return t.drop_duplicates("filename").set_index("filename")


def collect(root):
    root = Path(root)
    m = pd.read_csv(root / "outputs" / "manifest.csv")
    m = m[m.usable == "yes"]
    parts = []

    def add(d, family, level, sc, sub, draw, seed, image_set, margin):
        parts.append(pd.DataFrame({"family": family, "level": level, "scenario": sc, "subset": sub, "draw": int(draw), "seed": int(seed),
                                   "image_set": image_set, "filename": d.filename, "label": d.class_label.astype(int),
                                   "bias": d.bias_label.astype(int), "margin": margin}))

    for _, r in m[(m.family == "cnn") & (m.protocol.isin(["v2", "v2-balanced", "v2-balaugdrop", "v2-balaugfull"]))].iterrows():
        p = pd.read_csv(root / r.pred_csv)
        p = p[(p.split == "test") & (p.epoch_rule == "best_matched_val")]
        lv = {"v2": "plain", "v2-balanced": "balanced", "v2-balaugdrop": "balancedaug", "v2-balaugfull": "balancedaugfull"}[r.protocol]
        for src, dst in (("own", "own"), ("paired_nobias", "paired")):
            d = p[p.image_set == src]
            if len(d):
                add(d, "cnn", lv, r.scenario, r.subset, r.draw, r.train_seed, dst, d.logit_c1 - d.logit_c0)
    # secondary CNN checkpoint rules for the balanced arm and its plain counterpart (all rules reported, primary unchanged)
    for _, r in m[(m.family == "cnn") & (m.protocol.isin(["v2", "v2-balanced", "v2-balaugdrop", "v2-balaugfull"])) & m.scenario.isin(["near_bias", "far_bias", "no_bias"])
                  & m.subset.isin(["r0.95", "r0.80", "n740", "full"])].iterrows():
        p = pd.read_csv(root / r.pred_csv)
        for rule, suf in (("last", "last"), ("best_val_loss", "valloss")):
            q = p[(p.split == "test") & (p.epoch_rule == rule)]
            lv = {"v2": "plain_", "v2-balanced": "balanced_", "v2-balaugdrop": "balancedaug_", "v2-balaugfull": "balancedaugfull_"}[r.protocol] + suf
            for src, dst in (("own", "own"), ("paired_nobias", "paired")):
                d = q[q.image_set == src]
                if len(d):
                    add(d, "cnn", lv, r.scenario, r.subset, r.draw, r.train_seed, dst, d.logit_c1 - d.logit_c0)
    # plain_all: every plain diffusion run (final EMA) in the balanced cells, including the matched seeds 2,3 of 3 Dec
    df = m[(m.family == "diffusion") & m.protocol.isin(["v1", "v1-balanced"]) & m.selection.astype(str).str.startswith("final")
           & m.scenario.isin(["near_bias", "far_bias", "no_bias"]) & m.subset.isin(["r0.95", "r0.80", "n740", "full"])]
    for _, r in df.iterrows():
        p = pd.read_csv(root / r.pred_csv)
        if "image_set" not in p:  # 12 Nov evaluation schema: own images only, keyed by subject_id
            # subject_id is the position in the sorted test filenames (4 Dec check: class and bias labels agree for 499 of 499)
            ref = sorted(parts_first(parts, r.scenario).index)
            p = p[p.split == "test"].assign(image_set="own", filename=lambda x: [ref[i] for i in x.subject_id])
            chk = parts_first(parts, r.scenario).loc[p.filename]
            assert (chk.label.to_numpy() == p.class_label.to_numpy()).all() and (chk.bias.to_numpy() == p.bias_label.to_numpy()).all()
            if (r.run, r.subset, int(r.draw), int(r.train_seed)) == ("eval-near-r095", "r0.95", 0, 0):
                continue  # same model as evalx-near-r095-s0, which also has the twins
        if "noise_seed" in p:
            p = p[p.noise_seed == 0]
        if "split" in p:
            p = p[p.split == "test"]
        for iset in ("own", "paired"):
            d = p[p.image_set == iset]
            if len(d):
                add(d, "diffusion", "balanced" if r.protocol == "v1-balanced" else "plain_all", r.scenario, r.subset, r.draw, r.train_seed, iset, d.score_c0 - d.score_c1)
    for f in sorted(glob.glob(str(root / "outputs/kaggle/*/dfr-*/**/dfr_test_predictions.csv"), recursive=True)):
        run = Path(f).relative_to(root / "outputs/kaggle").parts[1]
        if run in ("dfr-cnn", "dfr-arms", "dfr-arms-smoke"):  # superseded first run; regularised arms are reported separately
            continue
        p = pd.read_csv(f)
        p = p[p["head"].isin(["dfr", "refit_unbalanced"])]
        p = p[[("/arm" not in x) and (x.split("/")[-2] not in ("aug", "allbn")) for x in p.model]]
        for (sc, sub, draw, seed, head, iset), d in p.groupby(["scenario", "subset", "draw", "seed", "head", "image_set"]):
            if sc == "no_bias" and iset == "paired":
                continue
            add(d, "cnn", "refit" if head == "dfr" else head, sc, sub, draw, seed, iset, d.logit_diff)
    for f, tag in [(str(root / "outputs/analysis/diff_refit/preds_1a.csv.gz"), "1a")] + [
            (g, "1b") for g in sorted(glob.glob(str(root / "outputs/kaggle/*/refit1b/preds_1b_w*.csv")))]:
        p = pd.read_csv(f)
        p = p[p.noise == 0]
        for (sc, sub, draw, seed, head, iset), d in p.groupby(["scenario", "subset", "draw", "seed", "head", "image_set"]):
            if head == "plain":
                if tag == "1b":
                    continue
                level = "plain"
            else:
                level = head.replace("refit", "refit" + tag)
            if sc == "no_bias" and iset == "paired":
                continue
            add(d, "diffusion", level, sc, sub, draw, seed, iset, d.margin)
    t = pd.concat(parts, ignore_index=True)
    dup = t.duplicated(KEY + ["image_set", "filename"])
    if dup.any():  # the same model twice (e.g. a CNN refit stored by two runs) must be identical or we stop
        g = t.groupby(KEY + ["image_set", "filename"]).margin.agg(["min", "max"])
        if ((g["max"] - g["min"]).abs() > 1e-3).any():
            print(g[(g["max"] - g["min"]).abs() > 1e-3].head())
            raise SystemExit("conflicting duplicate runs")
        t = t[~dup]
    out = root / "data" / "ladder_inputs"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "ladder.csv.gz", index=False)
    n = t[t.image_set == "own"].drop_duplicates(KEY).groupby(KEY[:4]).size()
    print(n.to_string())


def bootstrap(table, outdir):
    t = pd.read_csv(table)
    names = sorted(t.filename.unique())
    N = len(names)
    pos = {n: i for i, n in enumerate(names)}
    W = np.random.default_rng(SEED_W).multinomial(N, np.full(N, 1.0 / N), size=B).astype(np.float64)
    runs = {}
    for k, g in t.groupby(KEY):
        own = g[g.image_set == "own"].set_index("filename")
        assert len(own) == N, (k, len(own))
        own = own.loc[names]
        y, b, mo = own.label.to_numpy(), own.bias.to_numpy(), own.margin.to_numpy()
        ok, al = ((mo > 0).astype(int) == y).astype(float), b == y

        def gap(w):
            return 100 * ((w @ (ok * al)) / (w @ al.astype(float)) - (w @ (ok * ~al)) / (w @ (~al).astype(float)))

        r = {"gap": (gap(np.ones(N)), gap(W)),
             "acc": (100 * ok.mean(), 100 * (W @ ok) / N),
             "worst": 100 * min(ok[(y == c) & (b == v)].mean() for c in (0, 1) for v in (0, 1))}
        pr = g[g.image_set == "paired"].set_index("filename")
        if len(pr):
            mt = pr.loc[names].margin.to_numpy()
            s = (b == 1).astype(float)
            d = (mo - mt) / np.std(mt[b == 1]) * s
            r["twin"] = (d.sum() / s.sum(), (W @ d) / (W @ s))
        runs[k] = r
    cells = {}
    for k in runs:
        cells.setdefault(k[:4], {}).setdefault(k[4], []).append(k)

    def two_level(cell, name, f):
        """cell {draw: [unit]}; f(unit) -> (point, array B)."""
        draws = sorted(cell)
        point = np.mean([np.mean([f(u)[0] for u in cell[d]]) for d in draws])
        rng = np.random.default_rng([7, zlib.crc32(name.encode())])
        nd, ar = len(draws), np.arange(B)[:, None]
        ch = rng.integers(0, nd, size=(B, nd))
        tot = np.zeros(B)
        for j2 in range(nd):
            mat = np.empty((nd, B))
            for j, d in enumerate(draws):
                A = np.stack([f(u)[1] for u in cell[d]])
                idx = rng.integers(0, len(A), size=(B, len(A)))
                mat[j] = A[idx, ar].mean(1)
            tot += mat[ch[:, j2], np.arange(B)]
        return float(point), tot / nd

    rows = []

    def row(section, label, metric, point, arr, **kw):
        rows.append(dict(section=section, label=label, metric=metric, point=point, lo=np.percentile(arr, 2.5), hi=np.percentile(arr, 97.5), **kw))

    est = {}
    for c, cell in sorted(cells.items()):
        ks = [k for d in cell.values() for k in d]
        for metric in ("gap", "acc", "twin"):
            if not all(metric in runs[k] for k in ks):
                continue
            p, a = two_level(cell, "|".join(map(str, c)) + metric, lambda k: runs[k][metric])
            est[c + (metric,)] = (p, a)
            pts = [runs[k][metric][0] for k in ks]
            row("cell", " ".join(c), metric, p, a, family=c[0], level=c[1], scenario=c[2], subset=c[3], n_runs=len(ks), n_draws=len(cell),
                run_min=min(pts), run_max=max(pts), worst_group=float(np.mean([runs[k]["worst"] for k in ks])))
    for cnn, dif in PAIRS:
        for sc, sub in sorted({(c[2], c[3]) for c in cells}):
            for metric in ("gap", "twin", "acc"):
                a, b = ("cnn", cnn, sc, sub, metric), ("diffusion", dif, sc, sub, metric)
                if a in est and b in est:
                    row("cnn_minus_diffusion", f"{sc} {sub}: CNN {cnn} - diffusion {dif}", metric, est[a][0] - est[b][0], est[a][1] - est[b][1],
                        level=cnn, diff_level=dif, scenario=sc, subset=sub)
    for c, cell in sorted(cells.items()):
        fam, lv, sc, sub = c
        if lv == "plain":
            continue
        if lv.startswith("plain_"):
            continue
        base = (fam, {"balanced": "plain_all" if fam == "diffusion" else "plain", "balanced_last": "plain_last",
                      "balanced_valloss": "plain_valloss",
                      "balancedaug_last": "plain_last", "balancedaug_valloss": "plain_valloss",
                      "balancedaugfull_last": "plain_last", "balancedaugfull_valloss": "plain_valloss"}.get(lv, "plain"), sc, sub)
        if lv.startswith("balanced"):  # different trainings: independent groups
            for metric in ("gap", "twin", "acc"):
                if c + (metric,) in est and base + (metric,) in est:
                    row("minus_plain", " ".join(c), metric, est[c + (metric,)][0] - est[base + (metric,)][0],
                        est[c + (metric,)][1] - est[base + (metric,)][1], family=fam, level=lv, scenario=sc, subset=sub)
            continue
        paired = {d: [(k, ("%s" % fam, "plain") + k[2:]) for k in ks if (fam, "plain") + k[2:] in runs] for d, ks in cell.items()}
        paired = {d: v for d, v in paired.items() if v}
        for metric in ("gap", "twin", "acc"):
            if paired and all(metric in runs[x] for v in paired.values() for u in v for x in u):
                p, a = two_level(paired, "|".join(c) + metric + "d",
                                 lambda u: (runs[u[0]][metric][0] - runs[u[1]][metric][0], runs[u[0]][metric][1] - runs[u[1]][metric][1]))
                row("minus_plain", " ".join(c), metric, p, a, family=fam, level=lv, scenario=sc, subset=sub,
                    n_runs=sum(map(len, paired.values())))
    # difference in differences per level: biased cell minus the no-bias control of the same level and training size
    CTRL = {("near_bias", "full"): "full", ("far_bias", "full"): "full", ("near_bias", "r0.95"): "n740", ("near_bias", "r0.80"): "n740"}
    for c in sorted(cells):
        fam, lv, sc, sub = c
        if sc == "no_bias":
            continue
        base = (fam, "plain_all" if (lv == "plain" and fam == "diffusion") else lv, "no_bias", CTRL[(sc, sub)])
        if base + ("gap",) in est:
            for metric in ("gap", "acc"):
                row("did", " ".join(c), metric, est[c + (metric,)][0] - est[base + (metric,)][0], est[c + (metric,)][1] - est[base + (metric,)][1],
                    family=fam, level=lv, scenario=sc, subset=sub, control=" ".join(base))
    # worst-group accuracy (lowest of the four class by bias groups), two-level
    ytab = {}
    for k, g in t.groupby(KEY):
        own = g[g.image_set == "own"].set_index("filename").loc[names]
        y, b = own.label.to_numpy(), own.bias.to_numpy()
        ok = ((own.margin.to_numpy() > 0).astype(int) == y).astype(float)
        gm = [((y == c_) & (b == v)).astype(float) for c_ in (0, 1) for v in (0, 1)]
        ytab[k] = (100 * min(ok[m_ > 0].mean() for m_ in gm),
                   100 * np.min(np.stack([(W @ (ok * m_)) / np.maximum(W @ m_, 1) for m_ in gm]), axis=0))
    wg = {}
    for c, cell in sorted(cells.items()):
        wg[c] = two_level(cell, "|".join(map(str, c)) + "wg", lambda k: ytab[k])
        row("worst_group", " ".join(c), "worst_group", wg[c][0], wg[c][1], family=c[0], level=c[1], scenario=c[2], subset=c[3])
    for c in sorted(wg):
        d_ = ("diffusion", "plain_all" if c[1] == "plain" else c[1].replace("balancedaugfull", "balanced").replace("balancedaug", "balanced").replace("balanced_last", "balanced").replace("balanced_valloss", "balanced"), c[2], c[3])
        if c[0] == "cnn" and d_ in wg:
            row("worst_group_cnn_minus_diffusion", f"{c[2]} {c[3]}: CNN {c[1]} - diffusion {d_[1]}", "worst_group", wg[c][0] - wg[d_][0], wg[c][1] - wg[d_][1])
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    r = pd.DataFrame(rows)
    r.to_csv(outdir / "ladder_results.csv", index=False)
    pd.DataFrame([dict(zip(KEY, k), gap=v["gap"][0], acc=v["acc"][0], worst=v["worst"], twin=v.get("twin", (np.nan,))[0])
                  for k, v in runs.items()]).to_csv(outdir / "ladder_runs.csv", index=False)
    with open(outdir / "ladder_results.md", "w") as fh:
        for s, g in r.groupby("section", sort=False):
            fh.write(f"\n## {s}\n")
            for _, x in g.iterrows():
                fh.write(f"- {x.label} [{x.metric}]: {x.point:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]" + (f" (n={int(x.n_runs)})" if x.n_runs == x.n_runs else "") + "\n")
    print(f"{len(runs)} runs, {len(r)} rows")


if __name__ == "__main__":
    if "--collect" in sys.argv:
        collect(Path(__file__).resolve().parents[1])
    else:
        hits = glob.glob("/kaggle/input/**/ladder.csv.gz", recursive=True) or glob.glob("/kaggle/input/**/ladder.csv", recursive=True)
        bootstrap(hits[0], "/kaggle/working/ladder")
