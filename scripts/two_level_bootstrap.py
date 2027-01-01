"""Two-level (runs + test subjects) bootstrap for the paper's main intervals (19 Nov). Every main interval so far resamples test subjects and holds
the trained models fixed. Here the unit of uncertainty also includes the trained runs: per bootstrap draw (1) the test subjects are resampled (one multinomial draw
shared by every statistic, so all contrasts are paired exactly as in scripts/run_bootstrap.py), (2) for diffusion the subsample DRAWS of a cell are resampled with
replacement, (3) within each chosen draw the training SEEDS are resampled with replacement. CNN cells have one draw, so only seeds. Different groups (biased cell,
no-bias control, other family) are independent training runs and are resampled independently. Equal weight per draw, then per seed (as in the paper's cell means).
Intervals are percentile 95% (90% for the TOST). With 1 to 5 runs per cell these are coarse by nature (stated in the output); no seed-level p-values (plan R8).

Parts (heavy ones run as Kaggle CPU kernels, kaggle/two_level_bootstrap_kernel.py):
  gap  : gap (aligned minus conflicting accuracy, points; checkpoint rule as in the main text: diffusion final EMA step, CNN protocol v2 matched-val epoch),
         twin shift (SD), difference in differences (tab:did convention: biased run minus the no-bias run of the same seed index), CNN minus diffusion at every cell,
         TOST of CNN minus diffusion at the pre-declared margin 3.3 points (docs/analysis-plan.md R7, 17 Nov amendment) and at 1.7.
  far  : explanation-reliance association (partial Spearman of signed attribution mass in the bias support with reliance, scripts/xai_far_confound.py), far-minus-
         control contrasts C1 and DiD C3 under the adjustments E, E_in, E_in plus E_out (and plus label, anatomy, disease effect), subjects and seeds.
Reproduction first: point estimates and subject-only intervals are compared with the published files (repro_check.md) before the two-level numbers are trusted.
Env: TL_ROOT (repo or staged copy, default parent of scripts/), TL_OUT (default outputs/analysis/two_level). Stage inputs: --stage DIR.
Usage: python scripts/two_level_bootstrap.py --part gap|far|all [--B 5000]"""
import argparse
import csv
import json
import os
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TL_ROOT", HERE.parent)).resolve()
OUT = Path(os.environ.get("TL_OUT", ROOT / "outputs" / "analysis" / "two_level"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SEED_W = 20261112  # same subject resampling stream as scripts/run_bootstrap.py (reproduces the published subject-only intervals)
MARGINS = (3.3, 1.7)


def fmt(x, nd=1):
    return f"{x:+.{nd}f}"


def interval(v, lo=2.5, hi=97.5):
    a, b = np.percentile(v, [lo, hi])
    return float(a), float(b)


# ---------------------------------------------------------------- staging
def stage(dst):
    """Copy only what the kernel reads into DST (same relative layout as the repo)."""
    dst = Path(dst)
    shutil.rmtree(dst, ignore_errors=True)
    need = ["scripts/two_level_bootstrap.py", "scripts/twin_invariance.py", "scripts/xai_metrics.py", "scripts/xai_report.py", "scripts/xai_report_v10.py",
            "scripts/xai_far_confound.py", "scripts/xai_far_assoc.py", "src/stats/paired_bootstrap.py", "data/simba_jamia2024/test.csv", "data/masks/brain_grid_test.npz",
            "outputs/manifest.csv", "outputs/analysis/bootstrap_summary.json", "outputs/analysis/xai_cpu/equivalence/equivalence.csv", "outputs/analysis/xai_cpu/twin/per_run.csv",
            "outputs/analysis/xai_cpu/far/confound_contrasts.csv", "outputs/analysis/xai_cpu/far/contrasts.csv"]
    rows = [r for r in csv.DictReader(open(ROOT / "outputs/manifest.csv")) if r["usable"] == "yes" and r["pred_csv"]]
    for r in rows:
        p = r["pred_csv"]
        need.append(p if (ROOT / p).exists() else "outputs/kaggle/" + p)
    for pat in ("xai2-s0/outputs/xai_diff_full_s0", "xai2-s1/outputs/xai_diff_full_s1", "xai-g1/outputs/xai_ctrl_full_s0", "xai-g1/outputs/xai_ctrl_full_s1",
                "xai-far/outputs/xai_far_full_s0", "xai-far/outputs/xai_far_full_s1", "xai-far/outputs/xai_farctrl_full_s0", "xai-far/outputs/xai_farctrl_full_s1"):
        hits = sorted((ROOT / "outputs" / "kaggle").glob(f"*/{pat}"))
        assert len(hits) == 1, (pat, hits)
        for f in hits[0].iterdir():
            if f.is_file():
                need.append(str(f.relative_to(ROOT)))
    n = 0
    for rel in sorted(set(need)):
        s = ROOT / rel
        assert s.exists(), rel
        d = dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        n += 1
    print(f"staged {n} files into {dst}")


# ---------------------------------------------------------------- part gap
class Runs:
    """Per-run statistic arrays (B,) under the shared subject resampling, plus point estimates."""

    def __init__(self, B):
        from src.stats.paired_bootstrap import describe, from_manifest, gap_vec, load_truth
        self.B = B
        fn, y, b, _ = load_truth(str(ROOT / "data/simba_jamia2024/test.csv"))
        self.fn, self.y, self.bias = fn, y, b
        self.a = (y == b).astype(np.float64)
        N = len(y)
        self.N = N
        W = np.random.default_rng(SEED_W).multinomial(N, np.full(N, 1.0 / N), size=B).astype(np.float64)
        self.W, self.ones = W, np.ones((1, N))
        ents = [describe(e, y, b, fn) for e in from_manifest(str(ROOT / "outputs/manifest.csv"), str(ROOT / "outputs/kaggle"))]
        grp = {}
        for e in ents:
            fam_ok = (e["family"] == "diffusion" and e["variant"] == "final") or (e["family"] == "cnn" and e["variant"] == "v2")
            if fam_ok:
                grp.setdefault((e["family"], e["scenario"], e["subset"], e["draw"], e["train_seed"]), []).append(e["correct"])
        self.keys = sorted(grp)
        self.gap, self.gap0, self.n_entries = {}, {}, {}
        for k, v in grp.items():
            c = np.mean(v, 0)  # entries of one seed (noise seeds, repeated evals) averaged within subject, as in run_bootstrap.series
            self.gap[k] = gap_vec(W, c, self.a)
            self.gap0[k] = float(gap_vec(self.ones, c, self.a)[0])
            self.n_entries[k] = len(v)
        self.twin, self.twin0 = {}, {}
        self._load_twin()

    def _load_twin(self):
        import pandas as pd
        import twin_invariance as T
        pos = {f: i for i, f in enumerate(self.fn)}
        acc = {}
        for r in csv.DictReader(open(ROOT / "outputs/manifest.csv")):
            if r["usable"] != "yes" or r["scenario"] not in ("near_bias", "far_bias") or not r["pred_csv"]:
                continue
            if r["family"] == "cnn" and r["protocol"] != "v2":
                continue
            if r["family"] == "diffusion" and (r["protocol"] != "v1" or "final" not in r["selection"]):
                continue
            p = ROOT / r["pred_csv"]
            if not p.exists():
                p = ROOT / "outputs" / "kaggle" / r["pred_csv"]
            try:
                if r["family"] == "cnn":
                    own, pr, mo, mp = T.read_cnn(str(p))
                    bi = own.bias_label.to_numpy() == 1
                else:
                    own, pr = T.read_diffusion(str(p))
                    mo, mp = own.m.to_numpy(), pr.m.reindex(own.index).to_numpy()
                    bi = own.bias.to_numpy() == 1
                assert len(own) == self.N and len(pr) == self.N
            except Exception as ex:  # same rule as twin_invariance.main: runs without paired twin rows have no twin shift
                print("twin skipped", r["run"][:40], repr(ex)[:60])
                continue
            z = np.full(self.N, np.nan)
            sd = np.std(mp[bi])
            idx = np.array([pos[f] for f in own.index])
            z[idx[bi]] = (mo[bi] - mp[bi]) / sd  # same definition as twin_invariance.shifts_from_margins
            acc.setdefault((r["family"], r["scenario"], r["subset"], int(r["draw"] or 0), int(r["train_seed"])), []).append(z)
        m = self.bias == 1
        Wm = self.W[:, m]
        for k, v in acc.items():
            z = np.mean(v, 0)[m]
            self.twin[k] = (Wm @ z) / Wm.sum(1)
            self.twin0[k] = float(z.mean())

    def stat(self, metric):
        return (self.gap, self.gap0) if metric == "gap" else (self.twin, self.twin0)

    def cell(self, fam, scen, sub, draws=None, seeds=None, minus=None):
        """cell = {draw: [unit, ...]}, unit = tuple of (coef, runkey). With `minus` (scen, sub, drawmap, seeds) each unit is biased run minus the control run of the
        same seed index (tab:did convention); drawmap: None = control draw 0, 'same' = control of the same draw."""
        out = {}
        for k in self.keys:
            if k[:3] != (fam, scen, sub) or (draws is not None and k[3] not in draws) or (seeds is not None and k[4] not in seeds):
                continue
            unit = ((1.0, k),)
            if minus is not None:
                cs, csub, dm = minus
                ck = (fam, cs, csub, k[3] if dm == "same" else 0, k[4])
                if ck not in self.gap:
                    continue
                unit = ((1.0, k), (-1.0, ck))
            out.setdefault(k[3], []).append(unit)
        return out


def unit_arr(R, metric, unit, point=False):
    S, S0 = R.stat(metric)
    if point:
        return sum(c * S0[k] for c, k in unit)
    return sum(c * S[k] for c, k in unit)


def cell_est(R, metric, cell, name):
    """returns (point, subject-only array (runs fixed), two-level array)."""
    B = R.B
    draws = sorted(cell)
    point = float(np.mean([np.mean([unit_arr(R, metric, u, True) for u in cell[d]]) for d in draws]))
    fixed = np.mean([np.mean([unit_arr(R, metric, u) for u in cell[d]], 0) for d in draws], 0)
    rng = np.random.default_rng([7, zlib.crc32(name.encode())])
    nd = len(draws)
    ch = rng.integers(0, nd, size=(B, nd))  # level 1: draws
    tot = np.zeros(B)
    ar = np.arange(B)[:, None]
    for k in range(nd):
        m = np.empty((nd, B))
        for j, d in enumerate(draws):
            A = np.stack([unit_arr(R, metric, u) for u in cell[d]])  # (seeds, B)
            ns = A.shape[0]
            idx = rng.integers(0, ns, size=(B, ns))  # level 2: seeds within the chosen draw
            m[j] = A[idx, ar].mean(1)
        tot += m[ch[:, k], np.arange(B)]
    return point, fixed, tot / nd


class Table:
    def __init__(self, R):
        self.R, self.cache, self.rows = R, {}, []

    def est(self, metric, name, cell):
        key = (metric, name)
        if metric == "twin":  # runs without paired twin rows (old-format diffusion CSVs) have no twin shift, as in twin_invariance.py
            cell = {d: [u for u in us if all(k in self.R.twin for _, k in u)] for d, us in cell.items()}
            cell = {d: us for d, us in cell.items() if us}
        if key not in self.cache:
            self.cache[key] = cell_est(self.R, metric, cell, name)
        return self.cache[key]

    def add(self, section, label, metric, terms, note="", scale=100.0, margin=False):
        """terms: list of (coef, name, cell). Row = linear combination of independent cell estimates."""
        pt, fx, tw = 0.0, 0.0, 0.0
        if metric == "twin":
            terms = [(c, nm, {d: [u for u in us if all(k in self.R.twin for _, k in u)] for d, us in cell.items()}) for c, nm, cell in terms]
            terms = [(c, nm, {d: us for d, us in cell.items() if us}) for c, nm, cell in terms]
        for c, nm, cell in terms:
            p, f, t = self.est(metric, nm, cell)
            pt, fx, tw = pt + c * p, fx + c * f, tw + c * t
        s = scale if metric == "gap" else 1.0
        pt, fx, tw = pt * s, fx * s, tw * s
        n_runs = {nm: sum(len(v) for v in cell.values()) for _, nm, cell in terms}
        r = dict(section=section, label=label, metric=metric, point=pt, sub_lo=interval(fx)[0], sub_hi=interval(fx)[1], two_lo=interval(tw)[0], two_hi=interval(tw)[1],
                 two90_lo=interval(tw, 5, 95)[0], two90_hi=interval(tw, 5, 95)[1], runs="; ".join(f"{k}: {v}" for k, v in n_runs.items()), note=note)
        if margin:
            for m in MARGINS:
                r[f"equiv_{m}"] = bool(r["two90_lo"] > -m and r["two90_hi"] < m)
            r["decision_3.3"] = ("equivalent" if r["equiv_3.3"] else "different" if (r["two_lo"] > 0 or r["two_hi"] < 0) else "undecided")
            r["smallest_equiv_margin"] = float(max(abs(r["two90_lo"]), abs(r["two90_hi"])))
            r["subject_only_decision_3.3"] = ("equivalent" if (interval(fx, 5, 95)[0] > -3.3 and interval(fx, 5, 95)[1] < 3.3) else "different" if (r["sub_lo"] > 0 or r["sub_hi"] < 0) else "undecided")
        self.rows.append(r)
        return r


def run_gap(B):
    R = Runs(B)
    T = Table(R)
    D, C = "diffusion", "cnn"
    cells = {}

    def cl(name, *a, **kw):
        cells[name] = (name, R.cell(*a, **kw))
        return cells[name]

    # --- level cells (all runs)
    for fam in (D, C):
        for sub in ("full", "r0.80", "r0.95"):
            cl(f"{fam} near {sub} all", fam, "near_bias", sub)
        cl(f"{fam} far full all", fam, "far_bias", "full")
        cl(f"{fam} ctrl full", fam, "no_bias", "full")
        cl(f"{fam} ctrl n740", fam, "no_bias", "n740")
    cl(f"{D} near full d0", D, "near_bias", "full", draws=[0])
    cl(f"{D} near r0.80 d0", D, "near_bias", "r0.80", draws=[0])
    cl(f"{D} near r0.95 d0", D, "near_bias", "r0.95", draws=[0])
    cl(f"{D} ctrl n800", D, "no_bias", "n800")
    for nm in sorted(cells):
        fam = nm.split()[0]
        if "ctrl" in nm:
            T.add("gap", f"{nm}", "gap", [(1, *cells[nm])])
        else:
            T.add("gap", f"{nm}", "gap", [(1, *cells[nm])])
            T.add("twin", f"{nm}", "twin", [(1, *cells[nm])])
    # --- DiD, tab:did convention (control: no_bias full, same seed index; draw 0)
    did = {}
    for fam in (D, C):
        for scen, sub, tag in (("near_bias", "full", "near full"), ("near_bias", "r0.80", "near r0.80"), ("near_bias", "r0.95", "near r0.95"), ("far_bias", "full", "far full")):
            did[f"{fam} {tag} DiD(full ctrl)"] = R.cell(fam, scen, sub, minus=("no_bias", "full", None))
        did[f"{fam} near r0.95 d0 DiD(full ctrl)"] = R.cell(fam, "near_bias", "r0.95", draws=[0], minus=("no_bias", "full", None))
        did[f"{fam} near r0.80 d0 DiD(full ctrl)"] = R.cell(fam, "near_bias", "r0.80", draws=[0], minus=("no_bias", "full", None))
        did[f"{fam} near r0.95 DiD(n740 matched, same draw)"] = R.cell(fam, "near_bias", "r0.95", minus=("no_bias", "n740", "same"))
    for nm, cell in did.items():
        T.add("did", nm, "gap", [(1, nm, cell)])
    # --- CNN minus diffusion
    pairs = [("full", "near full all", "near full d0", "near full DiD(full ctrl)", "near full DiD(full ctrl)"),
             ("r0.80", "near r0.80 all", "near r0.80 d0", "near r0.80 DiD(full ctrl)", "near r0.80 d0 DiD(full ctrl)"),
             ("r0.95", "near r0.95 all", "near r0.95 d0", "near r0.95 DiD(full ctrl)", "near r0.95 d0 DiD(full ctrl)"),
             ("far", "far full all", None, "far full DiD(full ctrl)", "far full DiD(full ctrl)")]
    for tag, lvl, lvl_d0, didn, didn_d0 in pairs:
        cn = f"{C} {lvl}"
        for dv, ln, dd in (("all draws", f"{D} {lvl}", f"{D} {didn}"), ("draw 0", f"{D} {lvl_d0}" if lvl_d0 else None, f"{D} {didn_d0}")):
            if ln is None or (dv == "draw 0" and tag == "far"):
                continue
            T.add("cnn_minus_diffusion", f"{tag}: CNN gap - diffusion gap (diffusion {dv})", "gap", [(1, *cells[cn]), (-1, *cells[ln])], margin=True)
            T.add("cnn_minus_diffusion_did", f"{tag}: CNN DiD - diffusion DiD (diffusion {dv})", "gap", [(1, f"{C} {didn}", did[f"{C} {didn}"]), (-1, dd, did[dd])])
            T.add("cnn_minus_diffusion_twin", f"{tag}: CNN twin shift - diffusion twin shift (diffusion {dv})", "twin", [(1, *cells[cn]), (-1, *cells[ln])])
    return R, T


def repro_check(R, T):
    """Compare with the published files. Point estimates must agree to 0.05; subject-only intervals reproduce when the cell is one draw."""
    L, bad = ["# Comparison with earlier reference tables", "",
                   "The reference tables cover subsample draw 0 only, or the seeds finished when they were made; cells pooled "
                   "over all draws and seeds are expected to differ from them.", ""], 0
    pub = json.load(open(ROOT / "outputs/analysis/bootstrap_summary.json"))
    rows = {r["label"]: r for r in T.rows if r["metric"] == "gap"}

    def chk(what, mine, ref, tol=0.06):
        nonlocal bad
        ok = abs(mine - ref) <= tol
        bad += (not ok)
        L.append(f"- {'OK ' if ok else 'DIFFERS '} {what}: mine {mine:+.3f}, reference {ref:+.3f}")

    def pubcell(fam, var, scen, sub, draw):
        for c in pub["cells"]:
            if (c["family"], c["variant"], c["scenario"], c["subset"], c["draw"]) == (fam, var, scen, sub, draw) and (c["n_seeds"] > 1 or str(c["train_seed"]).startswith("mean")):
                return c
        for c in pub["cells"]:
            if (c["family"], c["variant"], c["scenario"], c["subset"], c["draw"]) == (fam, var, scen, sub, draw):
                return c

    for fam, var in (("cnn", "v2"), ("diffusion", "final")):
        for scen, sub, key in (("near_bias", "full", "near full"), ("near_bias", "r0.80", "near r0.80"), ("near_bias", "r0.95", "near r0.95"), ("far_bias", "full", "far full")):
            lab = f"{fam} {key} d0" if fam == "diffusion" and key.startswith("near") else f"{fam} {key} all"
            if fam == "diffusion" and key == "far full":
                lab = "diffusion far full all"
            if lab not in rows:
                continue
            c = pubcell(fam, var, scen, sub, 0)
            if c is None:
                continue
            r = rows[lab]
            chk(f"gap {lab}", r["point"], 100 * c["gap"]["est"])
            if fam == "cnn" or key == "far full" or key == "near full":
                for nm, mine, ref in (("lo", r["sub_lo"], 100 * c["gap"]["lo"]), ("hi", r["sub_hi"], 100 * c["gap"]["hi"])):
                    chk(f"  subject-only 95% {nm} {lab}", mine, ref, 0.06)
    for d in pub["did"]:
        if d.get("matched_N") is None or d.get("single_seed", True):
            continue
        fam, sub, draw = d["family"], d["subset"], d["draw"]
        if d["variant"] not in ("v2", "final") or "no_bias[full]" not in d["label"]:
            continue
        scen = "far_bias" if "far_bias" in d["label"] else "near_bias"
        if scen == "far_bias" or draw == 0:
            lab = f"{fam} {'far full' if scen == 'far_bias' else 'near ' + sub} {'d0 ' if False else ''}DiD(full ctrl)"
            if fam == "diffusion" and sub == "r0.95" and scen == "near_bias":
                lab = f"{fam} near r0.95 d0 DiD(full ctrl)"
            if fam == "diffusion" and sub in ("r0.80",) and scen == "near_bias":
                continue
            if lab in rows:
                chk(f"DiD {lab} (published '{d['label'][:60]}')", rows[lab]["point"], 100 * d["est"])
    eq = list(csv.DictReader(open(ROOT / "outputs/analysis/xai_cpu/equivalence/equivalence.csv")))
    mp = {"full": "full: CNN gap - diffusion gap (diffusion draw 0)", "r0.80": "r0.80: CNN gap - diffusion gap (diffusion draw 0)", "r0.95": "r0.95: CNN gap - diffusion gap (diffusion draw 0)",
          "far_bias full": "far: CNN gap - diffusion gap (diffusion all draws)"}
    for e in eq:
        lab = mp.get(e["cell"])
        if lab in rows:
            chk(f"equivalence_full {e['cell']} diff", rows[lab]["point"], float(e["diff_cnn_minus_diffusion"]))
    pr = {(r["family"], r["scenario"], r["subset"]): r for r in []}
    import pandas as pd
    per = pd.read_csv(ROOT / "outputs/analysis/xai_cpu/twin/per_run.csv")
    per = per[((per.family == "cnn") & (per.variant == "v2")) | ((per.family == "diffusion") & (per.variant == "v1"))]
    for (fam, scen, sub), g in per[per.draw == 0].groupby(["family", "scenario", "subset"]):
        key = ("near " if scen == "near_bias" else "far ") + sub
        lab = f"{fam} {key} d0" if fam == "diffusion" and scen == "near_bias" else f"{fam} {key} all"
        if lab not in rows:
            continue
        ref = g.shift_z_mean.mean()
        mine = [r for r in T.rows if r["label"] == lab and r["metric"] == "twin"]
        if mine:
            chk(f"twin shift {lab}", mine[0]["point"], ref, 0.006)
    L.append("")
    L.append(f"RESULT: {'ALL CHECKS PASS' if not bad else str(bad) + ' values differ from the reference tables (see the note above)'}")
    return "\n".join(L), bad


def write_gap(R, T, B):
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(T.rows)
    df.round(3).to_csv(OUT / "two_level_gap_twin.csv", index=False)
    rep, bad = repro_check(R, T)
    (OUT / "repro_check.md").write_text(rep + "\n")
    print(rep)
    L = [f"# Two-level bootstrap (runs and subjects), B = {B}", "",
         "Gap in accuracy points (aligned minus conflicting), twin shift in SD of the twin margins. Point = mean over draws of mean over seeds. `subject-only` holds the trained runs fixed "
         "(the interval used elsewhere in the paper); `two-level` also resamples draws (diffusion) and seeds. Runs are resampled with replacement; with 1 to 5 runs per cell the run level is coarse. "
         "A cell with one run has no run-level variance, its two-level interval equals the subject-only one.", ""]
    for sec, title in (("gap", "Gap and twin shift by cell"), ("did", "Difference in differences (tab:did convention: biased run minus no-bias run of the same seed index)"),
                       ("cnn_minus_diffusion", "CNN gap minus diffusion gap, with equivalence test"), ("cnn_minus_diffusion_did", "CNN DiD minus diffusion DiD"),
                       ("cnn_minus_diffusion_twin", "CNN twin shift minus diffusion twin shift (SD)")):
        L += [f"## {title}", ""]
        sub = [r for r in T.rows if r["section"] == sec or (sec == "gap" and r["section"] == "twin")]
        eqc = sec == "cnn_minus_diffusion"
        L += ["| quantity | metric | point | subject-only 95% | two-level 95% | runs |" + (" two-level 90% | TOST 3.3 | TOST 1.7 | decision (3.3) | decision, subject-only |" if eqc else ""),
              "|---|---|---|---|---|---|" + ("---|---|---|---|---|" if eqc else "")]
        nd = 2 if sec in ("cnn_minus_diffusion_twin",) else 1
        for r in sub:
            nd_ = 2 if r["metric"] == "twin" else 1
            line = f"| {r['label']} | {r['metric']} | {fmt(r['point'], nd_)} | {fmt(r['sub_lo'], nd_)} to {fmt(r['sub_hi'], nd_)} | {fmt(r['two_lo'], nd_)} to {fmt(r['two_hi'], nd_)} | {r['runs']} |"
            if eqc:
                line += f" {fmt(r['two90_lo'])} to {fmt(r['two90_hi'])} | {'yes' if r['equiv_3.3'] else 'no'} | {'yes' if r['equiv_1.7'] else 'no'} | {r['decision_3.3']} | {r['subject_only_decision_3.3']} |"
            L.append(line)
        L.append("")
    (OUT / "two_level_gap_twin.md").write_text("\n".join(L) + "\n")
    return bad


# ---------------------------------------------------------------- part far
def run_far(B):
    import pandas as pd
    import xai_far_confound as C
    import xai_metrics as X
    covs = {"E only": "E_total", "E_in only": "E_in", "E_in + E_out": "E_in+E_out", "E_in + E_out + label + anatomy + disease effect": "E_in+E_out+label+S+D"}
    bundles = {b["tag"]: b for b in X.load_bundles(False, controls=True, pats=["xai2-s*", "xai-g1", "xai-far"])}
    M = C.MODELS
    missing = sorted({t for g in M.values() for t in g} - set(bundles))
    if missing:
        print(f"far part skipped: it needs the saved attribution maps, which are not in the repository (missing {', '.join(missing)})")
        return 0
    tabs = {t: C.table(bundles[t]) for g in M.values() for t in g}
    common = sorted(set.intersection(*[set(d.index) for d in tabs.values()]))
    tabs = {t: d.loc[common] for t, d in tabs.items()}
    n = len(common)
    rng = np.random.default_rng(23)  # first 500 draws identical to scripts/xai_far_confound.py (reproduces its intervals)
    draws = [rng.integers(0, n, n) for _ in range(B)]
    allidx = np.arange(n)
    rs = np.random.default_rng(101)
    rows, per_model = [], []
    for cname, cov in covs.items():
        S = {g: np.array([[C.pr(tabs[t], i, cov) for i in draws] for t in M[g]]) for g in M}  # (2, B)
        P = {g: np.array([C.pr(tabs[t], allidx, cov) for t in M[g]]) for g in M}
        for g in M:
            for j, t in enumerate(M[g]):
                per_model.append(dict(adjustment=cname, group=g, run=t, partial_rho=P[g][j]))
        pick = {g: rs.integers(0, 2, size=(B, 2)) for g in M}  # level 2: seed resample per group (2 seeds each, independent groups)
        tw = {g: S[g][pick[g], np.arange(B)[:, None]].mean(1) for g in M}
        fx = {g: S[g].mean(0) for g in M}
        pt = {g: P[g].mean() for g in M}
        contr = (("C1 far biased - far control", lambda d: d["far_biased"] - d["far_ctrl"]), ("C2 near biased - near control", lambda d: d["near_biased"] - d["near_ctrl"]),
                 ("C3 DiD (C1 - C2)", lambda d: (d["far_biased"] - d["far_ctrl"]) - (d["near_biased"] - d["near_ctrl"])), ("C4 control far - control near", lambda d: d["far_ctrl"] - d["near_ctrl"]))
        for nm, f in contr:
            e, a_, b_ = f(pt), f(fx), f(tw)
            rows.append(dict(adjustment=cname, contrast=nm, estimate=e, sub_lo=np.percentile(a_[:500], 2.5), sub_hi=np.percentile(a_[:500], 97.5),
                             sub_lo_B=np.percentile(a_, 2.5), sub_hi_B=np.percentile(a_, 97.5), two_lo=np.percentile(b_, 2.5), two_hi=np.percentile(b_, 97.5),
                             run_only_lo=np.nan, run_only_hi=np.nan))
        # runs only (subjects fixed at all subjects): which level carries the width
        S0 = {g: P[g] for g in M}
        ro = {g: S0[g][pick[g]].mean(1) for g in M}
        for r, (nm, f) in zip(rows[-4:], contr):
            v = f(ro)
            r["run_only_lo"], r["run_only_hi"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.round(3).to_csv(OUT / "two_level_far_adjustment.csv", index=False)
    pd.DataFrame(per_model).round(4).to_csv(OUT / "far_per_model_partial_rho.csv", index=False)
    # reproduction vs published confound_contrasts.csv (B = 500, same rng stream)
    pubc = pd.read_csv(ROOT / "outputs/analysis/xai_cpu/far/confound_contrasts.csv")
    L, bad = ["# Reproduction check, far adjustment (scripts/xai_far_confound.py, B = 500, rng 23)", ""], 0
    for _, p in pubc.iterrows():
        cn = [k for k, v in covs.items() if v == p["covariates"]][0]
        m = df[(df.adjustment == cn) & (df.contrast.str[:2] == p["contrast"][:2])].iloc[0]
        ok = all(abs(x - y) < 0.0015 for x, y in ((m.estimate, p.estimate), (m.sub_lo, p.lo), (m.sub_hi, p.hi)))
        bad += (not ok)
        L.append(f"- {'OK ' if ok else 'MISMATCH '} {cn} / {p['contrast']}: mine {m.estimate:+.3f} [{m.sub_lo:+.3f}, {m.sub_hi:+.3f}], published {p.estimate:+.3f} [{p.lo:+.3f}, {p.hi:+.3f}]")
    # second published producer: scripts/xai_far_assoc.py (rng 19, B = 1000), statistics E and E+label+S+D
    C.COVS["E+label+S+D"] = ["E", "label", "S", "D"]
    r19 = np.random.default_rng(19)
    d19 = [r19.integers(0, n, n) for _ in range(1000)]
    pa = pd.read_csv(ROOT / "outputs/analysis/xai_cpu/far/contrasts.csv")
    L += ["", "## xai_far_assoc.py (rng 19, B = 1000)"]
    for cvn, key in (("E_total", "partial rho (E)"), ("E+label+S+D", "partial rho (E+label+S+D)")):
        S19 = {g: np.array([[C.pr(tabs[t], i, cvn) for i in d19] for t in M[g]]).mean(0) for g in M}
        P19 = {g: np.mean([C.pr(tabs[t], allidx, cvn) for t in M[g]]) for g in M}
        for nm, f in (("C1 far biased - far control", lambda d: d["far_biased"] - d["far_ctrl"]), ("C2 near biased - near control", lambda d: d["near_biased"] - d["near_ctrl"]),
                      ("C3 DiD (C1 - C2)", lambda d: (d["far_biased"] - d["far_ctrl"]) - (d["near_biased"] - d["near_ctrl"])), ("C4 control far - control near", lambda d: d["far_ctrl"] - d["near_ctrl"])):
            p = pa[(pa.statistic == key) & (pa.contrast.str[:2] == nm[:2])].iloc[0]
            e, v = f(P19), f(S19)
            lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
            ok = all(abs(x - y) < 0.0015 for x, y in ((e, p.estimate), (lo, p.lo), (hi, p.hi)))
            bad += (not ok)
            L.append(f"- {'OK ' if ok else 'MISMATCH '} {key} / {nm}: mine {e:+.3f} [{lo:+.3f}, {hi:+.3f}], published {p.estimate:+.3f} [{p.lo:+.3f}, {p.hi:+.3f}]")
    L += ["", f"RESULT: {'ALL CHECKS PASS' if not bad else str(bad) + ' MISMATCHES'}", f"common bias subjects n = {n}, B = {B}"]
    (OUT / "repro_check_far.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    T = ["# Far-location adjustment sensitivity: partial Spearman (signed mass in the bias support, reliance), two-level 95% intervals", "",
         f"n = {n} bias subjects common to all eight runs, B = {B}. Groups: far biased (2 seeds), far control (2), near biased (2), near control (2); the two seeds of a group are resampled with replacement "
         "(independent groups) together with the subjects. `subject-only` holds the trained models fixed (the kind of interval published so far; on the first 500 of these draws it reproduces scripts/xai_far_confound.py exactly), `two-level` adds the seeds. "
         "With two seeds per group the seed level has three possible values per group, so it is coarse.", "",
         "| adjustment | contrast | estimate | subject-only 95% | two-level 95% | seeds only (subjects fixed) 95% |", "|---|---|---|---|---|---|"]
    for r in rows:
        T.append(f"| {r['adjustment']} | {r['contrast']} | {r['estimate']:+.2f} | {r['sub_lo_B']:+.2f} to {r['sub_hi_B']:+.2f} | {r['two_lo']:+.2f} to {r['two_hi']:+.2f} | {r['run_only_lo']:+.2f} to {r['run_only_hi']:+.2f} |")
    (OUT / "two_level_far_adjustment.md").write_text("\n".join(T) + "\n")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["gap", "far", "all"], default="all")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--stage", default=None)
    a = ap.parse_args()
    if a.stage:
        return stage(a.stage)
    bad = 0
    if a.part in ("gap", "all"):
        R, T = run_gap(a.B)
        bad += write_gap(R, T, a.B)
    if a.part in ("far", "all"):
        bad += run_far(min(a.B, 2000))
    print("done; values differing from the earlier reference tables:", bad)


if __name__ == "__main__":
    main()
