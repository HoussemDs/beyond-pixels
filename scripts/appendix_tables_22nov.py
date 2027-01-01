"""Appendix tables of 22 Nov: raw-volume CNN base arm per cell and per seed under the three stored checkpoint rules
(matched-val primary, last epoch, natural-val loss), and the twin shift per CNN base run. Reads only stored summary.json files
(no model is run). Output: outputs/analysis/appendix/cnn_base_three_rules.csv and cnn_base_three_rules_cells.csv.
Run: .venv/bin/python scripts/appendix_tables_22nov.py"""
import csv, glob, json, re, collections
from pathlib import Path
R = Path(__file__).resolve().parents[1]
rows = []
for f in sorted(glob.glob(str(R / "outputs/kaggle/*/*/outputs/cnn_*_v2_*/seed*/summary.json"))):
    m = re.search(r"/(account-\w)/[^/]+/outputs/cnn_(\w+?)_v2_(\w+?)(?:_d(\d))?/seed(\d)/summary.json", f)
    if not m: continue
    acct, scen, sub, draw, seed = m.groups()
    res = json.load(open(f))["results"]
    r = dict(account=acct, scenario=scen, subset=sub, draw=draw or "0", seed=int(seed), run=f.split("/outputs/")[0].split("/")[-1])
    for k, nm in (("best_matched_val", "primary"), ("last", "last"), ("best_val_loss", "natval")):
        o = res[k + "/test/own"]; r[nm + "_gap"] = o["gap_aligned_minus_conflicting"] * 100; r[nm + "_acc"] = o["acc_all"] * 100
    rows.append(r)
rows.sort(key=lambda r: (r["scenario"], r["subset"], r["draw"], r["seed"]))
fn = ["account", "run", "scenario", "subset", "draw", "seed", "primary_gap", "primary_acc", "last_gap", "last_acc", "natval_gap", "natval_acc"]
with open(R / "outputs/analysis/appendix/cnn_base_three_rules.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fn, extrasaction="ignore"); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
cells = collections.defaultdict(list)
for r in rows: cells[(r["scenario"], r["subset"])].append(r)
with open(R / "outputs/analysis/appendix/cnn_base_three_rules_cells.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["scenario", "subset", "n", "draws", "rule", "mean", "min", "max", "mean_acc"])
    for (s, u), v in sorted(cells.items()):
        for nm in ("primary", "last", "natval"):
            g = [x[nm + "_gap"] for x in v]; a = [x[nm + "_acc"] for x in v]
            w.writerow([s, u, len(v), "".join(sorted({x["draw"] for x in v})), nm, f"{sum(g)/len(g):.1f}", f"{min(g):.1f}", f"{max(g):.1f}", f"{sum(a)/len(a):.1f}"])
print(len(rows), "runs")

# ---------------------------------------------------------------- typst row snippets for the appendix (paper appendix)
import pandas as pd
A = R / "outputs/analysis"
def sg(x, d=1):  # half-up rounding of the stored 4-decimal fraction (2 decimals in points), as the paper tables
    from decimal import Decimal, ROUND_HALF_UP
    s = str(Decimal(str(round(abs(x), 2 if d < 2 else 4))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
    return ("−" if x < 0 and float(s) != 0 else "+") + s
def rng(a, b): return f"{sg(a)} to {sg(b)}"
d = pd.DataFrame(rows); d["draw"] = d["draw"].astype(str)
def cellrow(label, sel, two):
    c = [label]
    for nm in ("primary", "natval", "last"):
        g = sel[nm + "_gap"]; c.append(f"{sg(g.mean())} ({rng(g.min(), g.max())})")
    c.append(two)
    return "  [" + "], [".join(c) + "],"
S = lambda sc, su, dr=None: d[(d.scenario == sc) & (d.subset == su) & ((d.draw == dr) if dr else True)]
ck = [cellrow("near_bias, full split (6)", S("near_bias", "full"), "+3.0, +21.4"),
      cellrow("near_bias, φ = 0.80, draw 0 (4)", S("near_bias", "r080", "0"), "+37.8, +61.1"),
      cellrow("near_bias, φ = 0.80, draws 0 to 2 (8)", S("near_bias", "r080"), "not run"),
      cellrow("near_bias, φ = 0.95, draw 0 (4)", S("near_bias", "r095", "0"), "not rerun (19 Nov: +79.9, +96.4)"),
      cellrow("near_bias, φ = 0.95, draws 0 to 2 (8)", S("near_bias", "r095"), "+80.7, +95.9"),
      cellrow("far_bias, full split (6)", S("far_bias", "full"), "+6.6, +29.2"),
      cellrow("no_bias, matched to φ = 0.95 (4)", S("no_bias", "n740"), "−8.2, +5.2"),
      cellrow("no_bias, full split (6)", S("no_bias", "full"), "−7.8, +5.3")]
(A / "appendix/tab_ckpt_rows.typ").write_text("\n".join(ck) + "\n")
# per-seed base table: one row per cell and draw
ps = []
for (sc, su, dr), g in d.groupby(["scenario", "subset", "draw"], sort=False):
    name = {"near_bias": "near", "far_bias": "far", "no_bias": "no bias"}[sc] + {"full": ", full", "r080": ", φ 0.80", "r095": ", φ 0.95", "n740": ", n740"}[su] + (f", draw {dr}" if su in ("r080", "r095") else "")
    f = lambda nm: ", ".join(sg(x) for x in g[nm + "_gap"])
    ps.append(f"  [{name}], [{', '.join(str(int(s)) for s in g.seed)}], [{f('primary')}], [{f('natval')}], [{f('last')}], [{', '.join(f'{x:.1f}' for x in g.primary_acc)}],")
(A / "appendix/tab_base_perseed_rows.typ").write_text("\n".join(ps) + "\n")
print("typst row snippets written")

# DFR per checkpoint rows
import ast
dd = pd.read_csv(A / "dfr/dfr_per_checkpoint.csv")
pr = []; tot = {"dfr": 0, "refit_unbalanced": 0}
nm = {"near_bias": "near", "far_bias": "far"}
for (sc, su, dr, sd), g in dd.groupby(["scenario", "subset", "draw", "seed"], sort=False):
    h = g.set_index("head")
    cm = {k: sum(1 for c in ast.literal_eval(h.loc[k, "C_chosen"]) if c == 1.0) for k in tot}
    for k in tot: tot[k] += cm[k]
    lab = (nm[sc] + {"full": " full", "r0.80": " φ 0.80", "r0.95": " φ 0.95"}[su] + (f" d{dr}" if su != "full" else "") + f" s{sd}").replace(" ", "~")
    o, f_, u = h.loc["orig"], h.loc["dfr"], h.loc["refit_unbalanced"]
    pr.append(f"  [{lab}], [{sg(o.gap)}], [{sg(f_.gap)}~({sg(f_.gap_lo)}~to~{sg(f_.gap_hi)})], [{sg(u.gap)}], [{o.acc:.1f}], [{f_.acc:.1f}], [{u.acc:.1f}], [{sg(o.twin_shift_sd, 2)}], [{sg(f_.twin_shift_sd, 2)}], [{o.flip_rate:.3f}], [{f_.flip_rate:.3f}], [{cm['dfr']}],")
(A / "appendix/tab_dfr_ckpt_rows.typ").write_text("\n".join(pr) + "\n")
print("C at grid max (of 120):", tot)
# arms per seed (raw-volume, near_bias r0.95 draw 0): three rules with accuracy
arms = collections.defaultdict(list)
for f in sorted(glob.glob(str(R / "outputs/kaggle/*/*/outputs/cnn_near_bias_v2*_r095_d0/seed*/summary.json"))):
    m = re.search(r"cnn_near_bias_v2(\w*)_r095_d0/seed(\d)", f)
    arm = m.group(1) or "base"
    if "cnn2stab-near" in f: arm = "stab_stale"
    if "cnn2all-near" in f: arm = "all_stale"
    if arm == "stabbn": arm = "stab"
    if arm == "allbn": arm = "all"
    res = json.load(open(f))["results"]
    acct = "PRO" if "account-b" in f else "EDU"
    arms[arm].append((int(m.group(2)), acct, f.split("/outputs/")[0].split("/")[-1], {k: (res[k + "/test/own"]["gap_aligned_minus_conflicting"] * 100, res[k + "/test/own"]["acc_all"] * 100) for k in ("best_matched_val", "last", "best_val_loss")}))
lab = {"base": "base", "dropout": "dropout", "aug": "augmentation", "stab": "stab (BN fix)", "dropstab": "dropout plus stab (BN fix)", "all": "all three (BN fix)", "augdrop": "augmentation plus dropout", "augstab": "augmentation plus stab (BN fix)", "stab_stale": "stab, stale BN (superseded)", "all_stale": "all three, stale BN (superseded)"}
ar = []
for a_ in ["base", "dropout", "aug", "stab", "dropstab", "all", "augdrop", "augstab", "stab_stale", "all_stale"]:
    for s, acct, kern, v in sorted(arms[a_]):
        p, l_, n_ = v["best_matched_val"], v["last"], v["best_val_loss"]
        flag = " (did not learn)" if p[1] < 60 else ""
        ar.append(f"  [{lab[a_]}], [{s}], [{acct}], [{sg(p[0])}{flag}], [{p[1]:.1f}], [{sg(l_[0])}], [{sg(n_[0])}], [{n_[1]:.1f}],")
(A / "appendix/tab_arms_perseed_rows.typ").write_text("\n".join(ar) + "\n")
# latent CNN arms
lt = pd.read_csv(A / "cnn_arms/latent_cnn_arms_table.csv")
lat = []
lname = {"base": "base", "base_b4": "base, batch 4", "base_b64": "base, batch 64", "base_gn": "base, GroupNorm", "dropout": "dropout", "aug": "augmentation", "stab": "stab", "dropstab": "dropout plus stab", "augdrop": "augmentation plus dropout", "augstab": "augmentation plus stab", "all": "all three", "all_gn": "all three, GroupNorm"}
for a_ in lname:
    b = lt[(lt.scenario == "near_bias") & (lt.arm == a_)].iloc[0]; c = lt[(lt.scenario == "no_bias") & (lt.arm == a_)].iloc[0]
    lat.append(f"  [{lname[a_]}], [{sg(b['mean'])}], [{sg(b.mn)} to {sg(b.mx)}], [{b.acc:.1f}], [{int(b.n_below20)} of 5], [{sg(c['mean'])}], [{c.acc:.1f}], [{b.src}],")
(A / "appendix/tab_latent_rows.typ").write_text("\n".join(lat) + "\n")
print("done")

# tests table rows (from cnn_arms/tests_vs_base.csv)
tv = pd.read_csv(A / "cnn_arms/tests_vs_base.csv")
def pf(x): return "n/a" if x != x else ("below 0.001" if x < 0.001 else (f"{x:.3f}" if x < 0.1 else f"{x:.2f}"))
tr = []
for a_ in tv.arm.unique():
    t = tv[tv.arm == a_]
    if t.arm.str.contains("pooled|post").any() and a_ not in lab.values() and a_ not in lab: pass
    def g(ref, key):
        r = t[(t.reference.str.startswith(ref)) & (t.test.str.contains(key, regex=False))]
        return r.iloc[0] if len(r) else None
    m0, m2 = g("base d0 (", "difference in mean gap"), g("base d0-2", "difference in mean gap")
    e0, e2 = g("base d0 (", "escape fraction (gap<20 and acc>=80)"), g("base d0-2", "escape fraction (gap<20 and acc>=80)")
    if m0 is None: continue
    tr.append(f"  [{a_.replace('POOLED all+augdrop+augstab (post hoc)', 'all, augdrop, augstab pooled (post hoc)')}], [{int(m0.n_arm)}], [{m0.arm_stat}], [{e0.arm_stat}], [{pf(e0.p)} / {pf(e2.p)}], [{pf(m0.p)} / {pf(m2.p)}], [{pf(m0.p_holm_over_7_arms)} / {pf(m2.p_holm_over_7_arms)}],")
(A / "appendix/tab_tests_rows.typ").write_text("\n".join(tr) + "\n")
print(len(tr), "tests rows")
