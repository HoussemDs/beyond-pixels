"""Analysis of the Deep Feature Reweighting (DFR) rerun, CSV level only (no volumes, no checkpoints, no GPU).

Inputs
  outputs/kaggle/account-b/dfr-cnn-rerun/dfr/dfr_results.csv           per checkpoint x head x image set metrics (kernel kaggle/dfr_kernel.py)
  outputs/kaggle/account-b/dfr-cnn-rerun/dfr/w*/dfr_test_predictions.csv  per-subject test margins of the heads dfr and refit_unbalanced
  outputs/manifest.csv + the CNN predictions.csv files: per-subject margins of the ORIGINAL head (checkpoint rule best matched-val), and the diffusion
  runs (final EMA step) used as reference. All via the machinery of scripts/two_level_bootstrap.py (same subject resampling stream, same two-level
  scheme: draws, then seeds, equal weights; shared multinomial subject draws so every contrast is paired on the test subjects).
Outputs: outputs/analysis/dfr/*.csv and dfr_analysis.md.
Heads: orig (plain CNN), dfr (last layer refit on a GROUP-BALANCED half of val, uses group labels of val), refit_unbalanced (same refit on the same number of
val subjects drawn at random, no balancing: ablation). Test set only scores; nothing is chosen on it.
Usage: .venv/bin/python scripts/dfr_analysis.py [--B 5000]
"""
import argparse
import glob
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import two_level_bootstrap as TL  # noqa: E402

RUN = ROOT / "outputs/kaggle/account-b/dfr-cnn-rerun/dfr"
RUNS = [RUN, ROOT / "outputs/kaggle/account-b/dfr-far45/dfr"]  # far seeds 4 and 5 added 24 Nov
OUT = ROOT / "outputs/analysis/dfr"
HEADS = ["orig", "dfr", "refit_unbalanced"]
SPLITS = [("near_bias", "full", "near full"), ("near_bias", "r0.80", "near r0.80"), ("near_bias", "r0.95", "near r0.95"), ("far_bias", "full", "far full")]


def pct(x, nd=1):
    return f"{x:+.{nd}f}"


def load_margins(R):
    """{(head, scen, sub, draw, seed): (own margin, paired margin)} in the subject order of R.fn (test.csv). margin = logit(disease) - logit(healthy)."""
    pos = {f: i for i, f in enumerate(R.fn)}
    N = len(R.fn)
    M = {}
    # dfr and refit_unbalanced from the kernel's prediction files
    p = pd.concat([pd.read_csv(f) for r_ in RUNS for f in sorted(glob.glob(str(r_ / "w*/dfr_test_predictions.csv")))])
    for (mid, head), g in p.groupby(["model", "head"]):
        scen, sub, d, s = g.scenario.iloc[0], g.subset.iloc[0], int(g.draw.iloc[0]), int(g.seed.iloc[0])
        arr = {}
        for iset in ("own", "paired"):
            h = g[g.image_set == iset]
            v = np.full(N, np.nan)
            v[[pos[f] for f in h.filename]] = h.logit_diff.to_numpy()
            assert not np.isnan(v).any() and len(h) == N, (mid, head, iset)
            arr[iset] = v
        M[(head, scen, sub, d, s)] = (arr["own"], arr["paired"])
    # orig head from the CNN predictions.csv (rule best_matched_val, same checkpoint as the packed one)
    man = pd.read_csv(ROOT / "outputs/manifest.csv")
    man = man[(man.family == "cnn") & (man.protocol == "v2") & (man.usable == "yes")]
    keys = {(k[1], k[2], k[3], k[4]) for k in M if k[0] == "dfr"}
    for _, r in man.iterrows():
        key = (r.scenario, r.subset, int(r.draw), int(r.train_seed))
        if key not in keys:
            continue
        q = pd.read_csv(ROOT / r.pred_csv)
        q = q[(q.split == "test") & (q.epoch_rule == "best_matched_val")]
        arr = {}
        for iset, nm in (("own", "own"), ("paired", "paired_nobias")):
            h = q[q.image_set == nm]
            v = np.full(N, np.nan)
            v[[pos[f] for f in h.filename]] = (h.logit_c1 - h.logit_c0).to_numpy()
            assert not np.isnan(v).any(), key
            arr[iset] = v
        M[("orig",) + key] = (arr["own"], arr["paired"])
    return M


class DFRRuns(TL.Runs):
    """TL.Runs plus per-run arrays for the DFR heads under the SAME subject resampling: gap, acc, aligned/conflicting acc, twin shift, flip rate."""

    def add_heads(self, M):
        from src.stats.paired_bootstrap import gap_vec
        y, a, W, N = self.y, self.a, self.W, self.N
        bi = self.bias == 1
        Wm = W[:, bi]
        self.S = {m: {} for m in ("gap", "acc", "alig", "conf", "twin", "flip")}
        self.S0 = {m: {} for m in self.S}
        self.S["gap"], self.S0["gap"] = dict(self.gap), dict(self.gap0)  # keep the diffusion and plain-CNN runs of TL.Runs
        self.S["twin"], self.S0["twin"] = dict(self.twin), dict(self.twin0)
        for (head, scen, sub, d, s), (mo, mp) in M.items():
            k = (head, scen, sub, d, s)
            pred = (mo > 0).astype(int)
            c = (pred == y).astype(np.float64)
            self.S["gap"][k] = gap_vec(W, c, a)
            self.S0["gap"][k] = float(gap_vec(self.ones, c, a)[0])
            self.S["acc"][k] = (W @ c) / N
            self.S0["acc"][k] = float(c.mean())
            wa, wc = W * a, W * (1 - a)
            self.S["alig"][k] = (wa @ c) / wa.sum(1)
            self.S0["alig"][k] = float(c[a == 1].mean())
            self.S["conf"][k] = (wc @ c) / wc.sum(1)
            self.S0["conf"][k] = float(c[a == 0].mean())
            sd = np.std(mp[bi])
            z = (mo - mp)[bi] / sd
            self.S["twin"][k] = (Wm @ z) / Wm.sum(1)
            self.S0["twin"][k] = float(z.mean())
            fl = ((mo > 0) != (mp > 0)).astype(np.float64)
            self.S["flip"][k] = (W @ fl) / N
            self.S0["flip"][k] = float(fl.mean())
        self.heads = sorted(M)
        self.S["acc"].update({}); 

    def stat(self, metric):
        if metric in self.S:
            return self.S[metric], self.S0[metric]
        return super().stat(metric)


def cell_units(R, head, scen, sub, minus=None, seeds_of=None):
    """{draw: [unit]} for DFR-run checkpoints of one split; unit = ((1, key),) or ((1, key), (-1, key of `minus` head, same checkpoint))."""
    out = {}
    for k in R.heads:
        if k[0] != head or k[1] != scen or k[2] != sub:
            continue
        u = ((1.0, k),)
        if minus is not None:
            u = ((1.0, k), (-1.0, (minus,) + k[1:]))
        out.setdefault(k[3], []).append(u)
    return out


def diffusion_units(R, scen, sub):
    return {d: us for d, us in R.cell("diffusion", scen, sub).items()}


def combine(R, metric, terms, scale):
    """terms: [(coef, name, cell)]; independent cells (separate run sets), paired subjects. Returns dict point/sub/two-level interval."""
    pt = fx = tw = 0.0
    nruns = {}
    for c, nm, cell in terms:
        if metric == "twin":  # runs without paired twin rows (old-format diffusion CSVs) have no twin shift, as in two_level_bootstrap.Table
            cell = {d: [u for u in us if all(k in R.S["twin"] for _, k in u)] for d, us in cell.items()}
            cell = {d: us for d, us in cell.items() if us}
        p, f, t = TL.cell_est(R, metric, cell, nm)
        pt, fx, tw = pt + c * p, fx + c * f, tw + c * t
        nruns[nm] = sum(len(v) for v in cell.values())
    pt, fx, tw = pt * scale, fx * scale, tw * scale
    return dict(point=pt, sub_lo=TL.interval(fx)[0], sub_hi=TL.interval(fx)[1], two_lo=TL.interval(tw)[0], two_hi=TL.interval(tw)[1],
                runs="; ".join(f"{k}: {v}" for k, v in nruns.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    R = DFRRuns(a.B)
    M = load_margins(R)
    R.add_heads(M)
    res = pd.concat([pd.read_csv(r_ / "dfr_results.csv") for r_ in RUNS], ignore_index=True)
    assert (res.image_set != "skipped").all()
    n_ckpt = res.model.nunique()

    # ---- consistency check: my per-subject recomputation equals the kernel's own numbers for every checkpoint/head/image set
    own = res[res.image_set == "own"]
    bad = 0
    for _, r in own.iterrows():
        k = (r["head"], r.scenario, r.subset, int(r.draw), int(r.seed))
        if abs(R.S0["gap"][k] * 100 - r.gap_aligned_minus_conflicting * 100) > 1e-6 or abs(R.S0["acc"][k] - r.acc_all) > 1e-9 or abs(R.S0["flip"][k] - r.flip_own_vs_paired) > 1e-9:
            bad += 1
    print(f"consistency: {len(own)} (checkpoint, head) rows, mismatches vs kernel numbers: {bad}")
    assert bad == 0

    # ---- per checkpoint table (point estimates, subject-only 95% interval of the gap)
    rows = []
    for k in R.heads:
        head, scen, sub, d, s = k
        g = R.S["gap"][k] * 100
        sel = res[(res.model == f"{scen}/{sub}/d{d}/seed{s}") & (res["head"] == head) & (res.image_set == "own")].iloc[0]
        rows.append(dict(scenario=scen, subset=sub, draw=d, seed=s, head=head, gap=R.S0["gap"][k] * 100, gap_lo=np.percentile(g, 2.5), gap_hi=np.percentile(g, 97.5),
                         acc=R.S0["acc"][k] * 100, acc_aligned=R.S0["alig"][k] * 100, acc_conflicting=R.S0["conf"][k] * 100, twin_shift_sd=R.S0["twin"][k],
                         flip_rate=R.S0["flip"][k], C_chosen=sel.C_chosen if isinstance(sel.C_chosen, str) else "", val_group_n=sel.val_group_n))
    per = pd.DataFrame(rows).sort_values(["scenario", "subset", "draw", "seed", "head"])
    per.to_csv(OUT / "dfr_per_checkpoint.csv", index=False)

    # ---- per split x head, two-level (draws then seeds) and subject-only intervals; diffusion reference on its own runs
    cells = []
    for scen, sub, lab in SPLITS:
        for head in HEADS:
            cu = cell_units(R, head, scen, sub)
            for metric, scale, nm in (("gap", 100, "gap"), ("acc", 100, "acc"), ("alig", 100, "acc_aligned"), ("conf", 100, "acc_conflicting"), ("twin", 1, "twin_shift_sd"), ("flip", 1, "flip_rate")):
                r = combine(R, metric, [(1.0, f"{head}|{scen}|{sub}|{metric}", cu)], scale)
                cells.append(dict(split=lab, head=head, metric=nm, **r))
        du = diffusion_units(R, scen, sub)
        for metric, scale, nm in (("gap", 100, "gap"), ("acc", 100, "acc"), ("twin", 1, "twin_shift_sd")):
            if metric == "acc":
                continue  # diffusion accuracy is read from the bootstrap summary (acc is not tracked in Runs); gap and twin are
            try:
                r = combine(R, metric, [(1.0, f"diffusion|{scen}|{sub}|{metric}", du)], scale)
                cells.append(dict(split=lab, head="diffusion", metric=nm, **r))
            except Exception as ex:  # noqa
                print("diffusion cell skipped", lab, metric, repr(ex)[:80])
    C = pd.DataFrame(cells)
    C.to_csv(OUT / "dfr_cells.csv", index=False)

    # ---- contrasts. (a) orig - dfr on the SAME checkpoints (paired), (b) unbalanced - dfr same checkpoints, (c) orig - unbalanced,
    # (d) dfr - diffusion and unbalanced - diffusion (independent run sets, paired subjects).
    con = []
    for scen, sub, lab in SPLITS:
        cu = {h: cell_units(R, h, scen, sub) for h in HEADS}
        for name, top, bot in (("orig minus dfr (gap removed by DFR)", "orig", "dfr"), ("refit_unbalanced minus dfr (effect of group balancing)", "refit_unbalanced", "dfr"),
                               ("orig minus refit_unbalanced (gap removed by refit alone)", "orig", "refit_unbalanced")):
            u = cell_units(R, top, scen, sub, minus=bot)
            for metric, scale, mn in (("gap", 100, "gap"), ("acc", 100, "acc"), ("flip", 1, "flip_rate"), ("twin", 1, "twin_shift_sd")):
                r = combine(R, metric, [(1.0, f"{name}|{scen}|{sub}|{metric}", u)], scale)
                con.append(dict(split=lab, contrast=name, metric=mn, **r))
        du = diffusion_units(R, scen, sub)
        for head, nm in (("dfr", "dfr minus diffusion"), ("refit_unbalanced", "refit_unbalanced minus diffusion"), ("orig", "orig CNN minus diffusion (DFR checkpoints only)")):
            for metric, scale, mn in (("gap", 100, "gap"), ("twin", 1, "twin_shift_sd")):
                r = combine(R, metric, [(1.0, f"{head}|{scen}|{sub}|{metric}", cu[head]), (-1.0, f"diffusion|{scen}|{sub}|{metric}", du)], scale)
                con.append(dict(split=lab, contrast=nm, metric=mn, **r))
    K = pd.DataFrame(con)
    K["verdict_two_level"] = np.where(K.two_hi < 0, "first below second", np.where(K.two_lo > 0, "first above second", "undecided"))
    K.to_csv(OUT / "dfr_contrasts.csv", index=False)

    # ---- pooled over the four near splits is not formed (different training sets); fraction of the gap removed per split, point estimates
    frac = []
    for scen, sub, lab in SPLITS:
        g = {h: C[(C.split == lab) & (C["head"] == h) & (C.metric == "gap")].point.iloc[0] for h in HEADS}
        frac.append(dict(split=lab, gap_orig=g["orig"], gap_dfr=g["dfr"], gap_unbalanced=g["refit_unbalanced"],
                         frac_removed_dfr=(g["orig"] - g["dfr"]) / g["orig"], frac_removed_unbalanced=(g["orig"] - g["refit_unbalanced"]) / g["orig"],
                         share_of_dfr_effect_from_refit_alone=(g["orig"] - g["refit_unbalanced"]) / (g["orig"] - g["dfr"])))
    F = pd.DataFrame(frac)
    F.to_csv(OUT / "dfr_gap_fraction.csv", index=False)

    # ---- sign check: how many checkpoints end with a NEGATIVE gap under dfr (over-correction), and the spread
    sp = per[per["head"] == "dfr"].groupby(["scenario", "subset"]).gap.agg(["min", "max", lambda x: int((x < 0).sum()), "count"])
    sp.columns = ["min", "max", "n_negative", "n"]

    write_md(R, C, K, F, per, sp, n_ckpt, a.B)
    print("written", OUT)


def ci(r, lvl="two"):
    return f"{pct(r[f'{lvl}_lo'])} to {pct(r[f'{lvl}_hi'])}"


def write_md(R, C, K, F, per, sp, n_ckpt, B):
    L = [f"# DFR rerun analysis (B = {B}; subject-level and two-level intervals)\n",
         f"{n_ckpt} base-arm CNN checkpoints (near_bias full seeds 0 to 5, r0.80 draw 0 seeds 0 to 3 and draw 1 seeds 0 to 1, r0.95 draw 0 seeds 0 to 3, draw 1 and 2 seeds 0 to 1, far_bias full seeds 0 to 5), "
         "heads orig, dfr, refit_unbalanced, image sets own and paired. Gap = aligned minus conflicting accuracy in points on the 499 test subjects (136 conflicting). "
         "`subject-only` holds the checkpoints fixed and resamples test subjects; `two-level` also resamples draws then seeds (scripts/two_level_bootstrap.py scheme, equal weights). "
         "Twin shift in SD of the twin margins (bias subjects), flip rate = share of all 499 subjects whose predicted class changes between the own and the no-bias twin image. "
         "DFR uses bias-group labels of the validation split; the plain CNN and the diffusion classifier do not (NOT like for like).\n"]
    L.append("## Per split and head (cell means over the DFR checkpoints; diffusion = all its runs of the cell)\n")
    L.append("| split | head | gap | subject-only 95% | two-level 95% | acc | acc aligned | acc conflicting | twin shift | flip rate | runs |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for lab in [s[2] for s in SPLITS]:
        for head in HEADS + ["diffusion"]:
            sub = C[(C.split == lab) & (C["head"] == head)].set_index("metric")
            if "gap" not in sub.index:
                continue
            g = sub.loc["gap"]
            f = lambda m, nd=1, s=False: (f"{sub.loc[m].point:{'+' if s else ''}.{nd}f}" if m in sub.index else "n/a")
            L.append(f"| {lab} | {head} | {pct(g.point)} | {pct(g.sub_lo)} to {pct(g.sub_hi)} | {pct(g.two_lo)} to {pct(g.two_hi)} | {f('acc')} | {f('acc_aligned')} | {f('acc_conflicting')} | "
                     f"{f('twin_shift_sd', 2, True)} | {f('flip_rate', 3)} | {g.runs.split(':')[-1].strip()} |")
    L.append("\n(Diffusion accuracy: see outputs/analysis/bootstrap_summary.md; DFR checkpoints are a subset of the CNN runs, so orig here can differ slightly from the all-runs cell means.)\n")
    L.append("## Contrasts (same checkpoints for head-vs-head; independent run sets for head-vs-diffusion)\n")
    L.append("| split | contrast | metric | point | subject-only 95% | two-level 95% | verdict (two-level) | runs |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in K.iterrows():
        nd = 2 if r.metric in ("twin_shift_sd", "flip_rate") else 1
        L.append(f"| {r.split} | {r.contrast} | {r.metric} | {r.point:+.{nd}f} | {r.sub_lo:+.{nd}f} to {r.sub_hi:+.{nd}f} | {r.two_lo:+.{nd}f} to {r.two_hi:+.{nd}f} | {r.verdict_two_level} | {' + '.join(x.split(': ')[-1] for x in r.runs.split('; '))} |")
    L.append("\n## Where does the gain come from (gap, points; point estimates)\n")
    L.append("| split | orig | dfr (balanced) | refit unbalanced | share removed by dfr | share removed by refit alone | refit alone as share of the dfr effect |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in F.iterrows():
        L.append(f"| {r.split} | {pct(r.gap_orig)} | {pct(r.gap_dfr)} | {pct(r.gap_unbalanced)} | {r.frac_removed_dfr:.0%} | {r.frac_removed_unbalanced:.0%} | {r.share_of_dfr_effect_from_refit_alone:.0%} |")
    L.append("\n## Spread of the dfr gap over checkpoints (points)\n")
    L.append("| scenario | subset | min | max | n negative | n |")
    L.append("|---|---|---|---|---|---|")
    for (sc, sb), r in sp.iterrows():
        L.append(f"| {sc} | {sb} | {r['min']:+.1f} | {r['max']:+.1f} | {int(r.n_negative)} | {int(r.n)} |")
    L.append("\n## Per checkpoint: gap in points (subject-only 95% for dfr), accuracy, flip rate\n")
    L.append("| checkpoint | gap orig | gap dfr [95%] | gap unbalanced | acc orig | acc dfr | acc unbalanced | flip orig | flip dfr |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for (sc, sb, d, sd), g in per.groupby(["scenario", "subset", "draw", "seed"]):
        h = g.set_index("head")
        L.append(f"| {sc} {sb} d{d} s{sd} | {h.loc['orig'].gap:+.1f} | {h.loc['dfr'].gap:+.1f} [{h.loc['dfr'].gap_lo:+.1f}, {h.loc['dfr'].gap_hi:+.1f}] | {h.loc['refit_unbalanced'].gap:+.1f} | "
                 f"{h.loc['orig'].acc:.1f} | {h.loc['dfr'].acc:.1f} | {h.loc['refit_unbalanced'].acc:.1f} | {h.loc['orig'].flip_rate:.3f} | {h.loc['dfr'].flip_rate:.3f} |")
    L.append("\nPer-checkpoint rows (gap with subject-only interval, accuracies, twin shift, flip, chosen C, val group sizes): dfr_per_checkpoint.csv.\n")
    L.append("""
## Leakage audit and scope (read from kaggle/dfr_kernel.py)

- Head fit and C choice use the natural VALIDATION split only (498 subjects, groups class x aligned = 70, 176, 72, 180). Each of 5 random half-splits: half A (balanced to its smallest group, about 35 per group, 140 subjects) trains an L1 logistic head, half B picks C by worst-group accuracy; final head = mean of the 5. Features standardised with val mean and SD (no test statistics).
- The test split (499 subjects, own images and subject-paired no-bias twins) only scores the final head once; the conflicting and counterfactual sets are never used for fitting or choice. Protocol and C grid were fixed in the kernel docstring before the first run; this rerun uses the identical protocol (24 instead of 14 checkpoints).
- The same val subjects also served the CNN checkpoint choice (matched-val subset, rule best_matched_val). This reuses val, not test; it is not leakage into the test numbers.
- DFR needs val group labels twice (balancing, and the worst-group score that picks C). The refit_unbalanced ablation drops only the balancing; its C choice still uses worst-group accuracy on val half B, so it is NOT label-free either.
- 77 of 120 chosen C values (64%) sit at the largest grid value 1.0 for dfr (54 of 120 for the unbalanced refit): the grid is truncated at the weak-regularisation end. Not tuned further (no post-hoc grid change).
- Only the 24 base-arm checkpoints (scripts/pack_dfr_ckpts.py) were run. The regularised pair arms (augdrop, augstab, dropstab, stabbn, dropout, all, stab) are NOT in this run, so no per-checkpoint DFR result exists for them; their bestmatched_fp16.pt files exist under outputs/kaggle/*/ and would need a further DFR kernel.
- r0.80 has draws 0 (seeds 0 to 3) and 1 (seeds 0 to 1) only; draw 2 was not packed. Cell means weight draws equally, so orig here (r0.80 +52.1) differs from the seed mean of draw 0 alone (+49.4). Diffusion references use all its runs of the cell from the live manifest (near full 4 seeds, r0.80 5 runs over 3 draws, r0.95 4 runs over 3 draws, far 4 seeds); diffusion twin shift covers only runs with paired twin rows.
""")
    (OUT / "dfr_analysis.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
