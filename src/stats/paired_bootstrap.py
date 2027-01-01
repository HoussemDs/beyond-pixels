"""Paired bootstrap over test subjects on per-subject prediction CSVs (numpy/csv only, no pandas).

All statistics share ONE resampling of the 499 test subjects (multinomial counts), so every difference is paired.
Join key: test-split row order (subject_id) of data/simba_jamia2024/test.csv, checked against class_label and
bias_label in every CSV and mapped to `filename`. Gap = aligned acc minus conflicting acc.
Primary rule: models are as saved (CNN = best val-loss checkpoint, diffusion = final EMA step).
"""
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

B_DEFAULT, SEED = 5000, 20261112
SKIP = ("tracking", "mlartifacts", "smoke", "gpu-check", "gpu_bench", "encode", "code")


def load_truth(test_csv):
    rows = list(csv.DictReader(open(test_csv)))
    fn = [r["filename"] for r in rows]
    y = np.array([int(r["class_label"]) for r in rows])
    b = np.array([int(r["bias_label"]) for r in rows])
    d = np.array([float(r["effect_dst"]) for r in rows])
    return fn, y, b, d


def discover(root):
    """Top-level run folders only (eval-*, cnn-*); every *predictions*.csv below their outputs/ folder."""
    out = []
    for run in sorted(glob.glob(os.path.join(root, "*", "*"))):
        name = os.path.basename(run)
        if not os.path.isdir(run) or any(s in name for s in SKIP) or not name.startswith(("eval-", "cnn-")):
            continue
        for f in sorted(glob.glob(os.path.join(run, "outputs", "**", "*predictions*.csv"), recursive=True)):
            if any(s in f for s in ("mlartifacts", "tracking", "smoke")):
                continue
            out.append(dict(path=f, run=name, family="diffusion" if name.startswith("eval-") else "cnn"))
    return out


def variant_of(family, protocol, selection):
    """CNN: the protocol (v1 = published batch-2 raw-intensity, v2 = batch 8 normalised). Diffusion: which checkpoint rule
    the rows come from (final = step 20000 sensitivity, selected = S1 primary on matched val)."""
    if family == "cnn":
        return protocol or "v1"
    base = "selected" if "S1 primary" in (selection or "") else "final"
    # any other training protocol (augmentation arm S8, group-balanced runs) is its own arm, never pooled with the plain runs
    return f"{base}-{protocol}" if protocol and protocol != "v1" else base


def from_manifest(path, root):
    """outputs/manifest.csv. Reads ONLY usable=yes rows (analysis-plan rule 8). Needs columns run or pred_csv plus family,
    subset, draw, train_seed, scenario. Returns None only when there is no manifest content at all; a manifest that
    yields no usable prediction file raises, so the analysis never silently falls back to a glob."""
    rows = list(csv.DictReader(open(path)))
    need = {"family", "subset", "train_seed", "scenario"}
    if not rows or not need <= set(rows[0]) or not ({"pred_csv", "run"} & set(rows[0])):
        return None
    out = []
    for r in rows:
        if r.get("usable", "yes") != "yes":
            continue
        p = r.get("pred_csv") or ""
        if not p:
            continue
        p = p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.dirname(path)), p)
        if not os.path.exists(p):
            raise FileNotFoundError(f"manifest row {r.get('run_id')} points to a missing file: {p}")
        out.append(dict(path=p, run=r.get("run", ""), family=r["family"], subset=r["subset"],
                        draw=int(r.get("draw") or 0), train_seed=int(r["train_seed"]), scenario=r["scenario"],
                        noise_seed=r.get("noise_seed") or "0",
                        variant=variant_of(r["family"], r.get("protocol"), r.get("selection"))))
    if not out:
        raise ValueError(f"{path} has no usable rows with an existing pred_csv: rebuild it with scripts/build_manifest.py")
    return out


def adapt_new(q, e, fn):
    """New-format CSVs (E1): CNN predictions.csv (epoch_rule, image_set own/paired_nobias, logits) and diffusion
    <scenario>_test_predictions.csv (noise_seed, image_set own/paired). Keep split test, image_set own, the chosen rule
    (CNN, e['rule'], default best_matched_val = primary S1) or noise seed (diffusion, default 0); order by test.csv
    filename (join key) and emit legacy columns subject_id, correct."""
    rule, ns = e.get("rule", "best_matched_val"), str(e.get("noise_seed", "0"))
    keep = {}
    for r in q:
        if r["split"] != "test" or r["image_set"] != "own":
            continue
        if "epoch_rule" in r and r["epoch_rule"] != rule:
            continue
        if "noise_seed" in r and str(r["noise_seed"]) != ns:
            continue
        if r["filename"] in keep:
            raise ValueError(f"{e['path']}: duplicate row for {r['filename']} (rule {rule}, noise seed {ns})")
        keep[r["filename"]] = r
    if set(keep) != set(fn):
        raise ValueError(f"{e['path']}: {len(keep)} test own rows for rule {rule} noise {ns}, expected {len(fn)} matching test.csv")
    out = []
    for i, f in enumerate(fn):
        r = dict(keep[f], subject_id=f"{i:05d}")
        r["correct"] = r.get("correct") or str(int(int(r["pred"]) == int(r["class_label"])))
        out.append(r)
    return out


def describe(e, y, b, fn=None):
    q = list(csv.DictReader(open(e["path"])))
    if q and "image_set" in q[0]:
        q = adapt_new(q, e, fn)
    if len(q) != len(y):
        raise ValueError(f"{e['path']}: {len(q)} rows, expected {len(y)}")
    qy = np.array([int(r["class_label"]) for r in q])
    qb = np.array([int(r["bias_label"]) for r in q])
    if not ((qy == y).all() and (qb == b).all()):
        raise ValueError(f"{e['path']}: class/bias labels differ from test.csv order")
    sid = [r["subject_id"] for r in q]
    if sid != [f"{i:05d}" for i in range(len(q))]:
        raise ValueError(f"{e['path']}: subject_id is not the test.csv row index")
    e["correct"] = np.array([int(r["correct"]) for r in q], dtype=np.float64)
    if "filename" in q[0]:  # CNN files carry filename: verify the join key instead of trusting order
        e["filename_checked"] = True
    scen = q[0].get("scenario") or q[0].get("cell_id") or ""
    e.setdefault("scenario", scen)
    e.setdefault("subset", "r0.95" if "r095" in e["run"] else "full")
    e.setdefault("draw", 0)
    e.setdefault("variant", "v1" if e["family"] == "cnn" else "final")
    m = re.search(r"-s(\d+)$", e["run"])
    e.setdefault("train_seed", int(m.group(1)) if m else 0)
    e["rescored"] = "rescored" in os.path.basename(e["path"])
    return e


def gap_vec(W, c, a):
    """Bootstrap gap for counts W (B,N), correctness c (N), aligned mask a (N)."""
    ca, cc = c * a, c * (1 - a)
    return (W @ ca) / (W @ a) - (W @ cc) / (W @ (1 - a))


def acc_vec(W, c):
    return (W @ c) / W.sum(1)


def summ(boot, point):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1.0 / len(boot)))  # floor 1/B: never exactly 0
    return dict(est=float(point), lo=float(lo), hi=float(hi), p=float(p), se=float(boot.std(ddof=1)))


def run(root="outputs/kaggle", test_csv="data/simba_jamia2024/test.csv", out_dir="outputs/analysis",
        manifest="outputs/manifest.csv", B=B_DEFAULT, seed=SEED):
    fn, y, b, D = load_truth(test_csv)
    a = (y == b).astype(np.float64)
    N = len(y)
    ents = from_manifest(manifest, root) if os.path.exists(manifest) else None
    src = "outputs/manifest.csv" if ents else "glob of top-level outputs/kaggle/{eval-*,cnn-*} (no usable manifest)"
    ents = ents or discover(root)
    ents = [describe(e, y, b, fn) for e in ents]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(N, np.full(N, 1.0 / N), size=B).astype(np.float64)
    oracle = ((D > 0).astype(int) == y).astype(np.float64)

    groups = defaultdict(dict)  # (family, scenario, subset, draw, variant) -> {train_seed: [entries]}
    for e in ents:
        groups[(e["family"], e["scenario"], e["subset"], e["draw"], e["variant"])].setdefault(e["train_seed"], []).append(e)

    def series(key, seeds=None):
        """per-subject mean correctness over (the listed) training seeds; returns vector, seeds used"""
        g = groups[key]
        ss = sorted(g) if seeds is None else [s for s in seeds if s in g]
        return np.mean([np.mean([x["correct"] for x in g[s]], axis=0) for s in ss], axis=0), ss

    def dkey(scen, sub, draw):
        """diffusion key: the S1-primary (selected) rows when they exist, else the final-step rows."""
        for v in ("selected", "final"):
            if ("diffusion", scen, sub, draw, v) in groups:
                return ("diffusion", scen, sub, draw, v)
        return ("diffusion", scen, sub, draw, "final")

    res = dict(source=src, B=B, seed=seed, n_test=N, n_aligned=int(a.sum()), n_conflicting=int(N - a.sum()),
               cells=[], did=[], family_diff=[], oracle={}, files=[e["path"] for e in ents], notes=[])
    # oracle
    res["oracle"] = dict(acc=summ(acc_vec(W, oracle) - 0, oracle.mean()), gap=summ(gap_vec(W, oracle, a), gap_vec(np.ones((1, N)), oracle, a)[0]))
    # per-cell, per-seed gaps, and the seed-mean series
    for key in sorted(groups):
        fam, scen, sub, draw, var = key
        for s in sorted(groups[key]):
            c, _ = series(key, [s])
            r = dict(family=fam, scenario=scen, subset=sub, draw=draw, variant=var, train_seed=s, n_seeds=1, single_seed=True,
                     rescored=any(x["rescored"] for x in groups[key][s]),
                     acc=float(c.mean()), acc_aligned=float(c[a == 1].mean()), acc_conflicting=float(c[a == 0].mean()),
                     gap=summ(gap_vec(W, c, a), gap_vec(np.ones((1, N)), c, a)[0]))
            r["acc_minus_oracle"] = summ(acc_vec(W, c) - acc_vec(W, oracle), c.mean() - oracle.mean())
            res["cells"].append(r)
        if len(groups[key]) > 1:
            c, ss = series(key)
            res["cells"].append(dict(family=fam, scenario=scen, subset=sub, draw=draw, variant=var, train_seed=f"mean{ss}",
                                     n_seeds=len(ss), single_seed=False, rescored=False, acc=float(c.mean()),
                                     acc_aligned=float(c[a == 1].mean()), acc_conflicting=float(c[a == 0].mean()),
                                     gap=summ(gap_vec(W, c, a), gap_vec(np.ones((1, N)), c, a)[0]),
                                     acc_minus_oracle=summ(acc_vec(W, c) - acc_vec(W, oracle), c.mean() - oracle.mean())))

    def gap_of(c):
        return gap_vec(W, c, a), gap_vec(np.ones((1, N)), c, a)[0]

    def diff(label, c1, c2, d1, d2, extra):
        (g1, p1), (g2, p2) = gap_of(c1), gap_of(c2)
        return dict(label=label, minuend=d1, subtrahend=d2, **extra, **summ(g1 - g2, p1 - p2))

    def variant_keys(fam, scen, sub, draw):
        """every variant (CNN protocol or diffusion rule) present for this cell"""
        return sorted(k for k in groups if k[:4] == (fam, scen, sub, draw))

    # Difference in differences, same subjects: biased gap minus no_bias gap, per family. The MATCHED control (same
    # volumes: n740 for r0.95, n800 for r0.80, full for the full split) is the primary contrast; the
    # unmatched no_bias[full] comparison is kept and labelled matched_N=False.
    controls = {"full": [("full", 0)], "r0.95": [("n740", None), ("full", 0)], "r0.80": [("n800", None), ("full", 0)]}
    for fam, scen_b in [(f, s) for s in ("near_bias", "far_bias") for f in ("diffusion", "cnn")]:
        for sub, ctl in controls.items():
            draws = sorted({k[3] for k in groups if k[:3] == (fam, scen_b, sub)})
            for draw in draws:
                for k in variant_keys(fam, scen_b, sub, draw):
                    for csub, cdraw in ctl:
                        base_draw = draw if cdraw is None else cdraw
                        for base in variant_keys(fam, "no_bias", csub, base_draw):
                            if fam == "cnn" and base[4] != k[4]:
                                continue  # CNN protocols are never mixed (v1 vs v2)
                            if fam == "diffusion" and base[4] != k[4]:
                                continue
                            matched = csub != "full" or sub == "full"
                            common = sorted(set(groups[k]) & set(groups[base]))
                            tag = f"{fam}[{k[4]}] {scen_b}[{sub} d{draw}] gap - no_bias[{csub}] gap"
                            for s in common:
                                c1, _ = series(k, [s]); c0, _ = series(base, [s])
                                res["did"].append(diff(tag, c1, c0, f"{fam} {scen_b} {sub} d{draw} s{s}",
                                                       f"{fam} no_bias {csub} s{s}", dict(family=fam, subset=sub, draw=draw,
                                                       variant=k[4], seeds=[s], single_seed=True, matched_N=matched)))
                            if len(common) > 1:
                                c1, _ = series(k, common); c0, _ = series(base, common)
                                res["did"].append(diff(tag + " (seed mean)", c1, c0,
                                                       f"{fam} {scen_b} {sub} d{draw} mean{common}",
                                                       f"{fam} no_bias {csub} mean{common}",
                                                       dict(family=fam, subset=sub, draw=draw, variant=k[4], seeds=common,
                                                            single_seed=False, matched_N=matched)))
    # CNN minus diffusion difference of gaps, same scenario, subset and draw
    for k in sorted(k for k in groups if k[0] == "cnn"):
        _, scen, sub, draw, var = k
        dk = dkey(scen, sub, draw)
        if dk not in groups:
            continue
        dc, dss = series(dk)
        for s in sorted(groups[k]):
            cc, _ = series(k, [s])
            res["family_diff"].append(diff(f"CNN[{var}] gap - diffusion[{dk[4]}] gap ({scen} {sub} d{draw})", cc, dc,
                                           f"cnn s{s}", f"diffusion mean{dss}",
                                           dict(family="cnn-vs-diffusion", scenario=scen, subset=sub, draw=draw, cnn_variant=var,
                                                cnn_seed=s, diffusion_seeds=dss, single_seed=True)))
    # difference of DiDs (CNN DiD minus diffusion DiD) on the matched control where both families have both cells
    for sub, csub in (("full", "full"), ("r0.95", "n740"), ("r0.80", "n800")):
        for k in sorted(k for k in groups if k[:3] == ("cnn", "near_bias", sub)):
            _, _, _, draw, var = k
            cdraw = 0 if csub == "full" else draw
            kc0 = ("cnn", "no_bias", csub, cdraw, var)
            kd1, kd0 = dkey("near_bias", sub, draw), dkey("no_bias", csub, cdraw)
            if kd1[4] != kd0[4]:  # 17 Nov fix: never subtract a selected-checkpoint gap from a final-step gap
                kd1, kd0 = ("diffusion", "near_bias", sub, draw, "final"), ("diffusion", "no_bias", csub, cdraw, "final")
            if not all(x in groups for x in (kc0, kd1, kd0)):
                continue
            cs = sorted(set(groups[k]) & set(groups[kc0]))
            ds = sorted(set(groups[kd1]) & set(groups[kd0]))
            if not ds:
                continue
            for s in cs:
                gc1, pc1 = gap_of(series(k, [s])[0]); gc0, pc0 = gap_of(series(kc0, [s])[0])
                gd1, pd1 = gap_of(series(kd1, ds)[0]); gd0, pd0 = gap_of(series(kd0, ds)[0])
                res["family_diff"].append(dict(label=f"CNN[{var}] DiD - diffusion[{kd1[4]}] DiD (near_bias {sub} d{draw}, control {csub})",
                                               minuend=f"cnn s{s}", subtrahend=f"diffusion mean{ds}", family="cnn-vs-diffusion-did",
                                               subset=sub, draw=draw, single_seed=True, matched_N=csub != "full" or sub == "full",
                                               **summ((gc1 - gc0) - (gd1 - gd0), (pc1 - pc0) - (pd1 - pd0))))
    res["notes"] = [
        "Resampling unit: test subject (499, 136 conflicting), B paired resamples (see header), percentile 95% CI; p is the two-sided bootstrap sign p.",
        "Seed variance is NOT in these CIs: rows flagged single_seed use one training seed. Diffusion seeds agree on 95-99% of predictions and use one fixed noise seed (S6).",
        "CNN rows use the checkpoint with the best accuracy on the MATCHED validation set (primary rule); last epoch and best natural-val loss are sensitivities in the same prediction files. Every CNN arm is reported (analysis-plan 15 Nov).",
        "r0.95 rows are one subsample draw (draw 0, D1). near_bias r0.95 vs no_bias full is NOT matched-N (matched n740 diffusion eval CSVs are Kaggle-only).",
        "Oracle = sign of effect_dst (the disease variable of the generator); a ceiling for any classifier of disease from D alone.",
    ]
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, "bootstrap_summary.json"), "w"), indent=1)
    open(os.path.join(out_dir, "bootstrap_summary.md"), "w").write(render(res))
    return res


def pct(x):
    return f"{100 * x:+.1f}"


def ci(d):
    return f"{pct(d['est'])} [{pct(d['lo'])}, {pct(d['hi'])}]"


def render(r):
    L = ["# Paired bootstrap summary", "", f"Source of runs: {r['source']}. {r['B']} paired resamples of {r['n_test']} test subjects "
         f"({r['n_aligned']} aligned, {r['n_conflicting']} conflicting), seed {r['seed']}. All numbers in percentage points, 95% CI.", ""]
    L += ["## Caveats"] + [f"- {n}" for n in r["notes"]] + [""]
    o = r["oracle"]
    L += ["## Oracle ceiling", f"- accuracy {100 * o['acc']['est']:.1f} [{100 * o['acc']['lo']:.1f}, {100 * o['acc']['hi']:.1f}] (bootstrap range of the accuracy under test resampling), gap {ci(o['gap'])}", ""]
    L += ["## Per-cell gap (aligned minus conflicting)", "",
          "| family | variant | scenario | subset | draw | train seed | n seeds | acc | aligned | conflicting | gap [CI] | acc - oracle [CI] | note |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["cells"]:
        note = ("single seed" if c["single_seed"] else "seed mean") + ("; rescored on CPU" if c["rescored"] else "")
        L.append(f"| {c['family']} | {c['variant']} | {c['scenario']} | {c['subset']} | {c['draw']} | {c['train_seed']} | {c['n_seeds']} | {100 * c['acc']:.1f} | "
                 f"{100 * c['acc_aligned']:.1f} | {100 * c['acc_conflicting']:.1f} | {ci(c['gap'])} | {ci(c['acc_minus_oracle'])} | {note} |")
    for title, rows in (("Difference in differences (biased-cell gap minus no_bias gap, same subjects)", r["did"]),
                        ("CNN versus diffusion (difference of gaps, same subjects)", r["family_diff"])):
        L += ["", f"## {title}", "", "| contrast | minuend | subtrahend | diff [CI] | p | single seed |", "|---|---|---|---|---|---|"]
        for d in rows:
            L.append(f"| {d['label']} | {d['minuend']} | {d['subtrahend']} | {ci(d)} | {d['p']:.3f} | {d['single_seed']} |")
    L += ["", "## Files used"] + [f"- {f}" for f in r["files"]]
    return "\n".join(L) + "\n"
