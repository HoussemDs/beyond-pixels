"""Family comparison on the identical latent grid (19 Nov): latent-CNN (lcnn, kaggle/lcnn_xai_kernel.py) vs diffusion,
near and far, biased models vs matched no-bias controls, same 248 bias subjects, same support E, same brain mask and metric code.
Reads only small saved tables (no map bundles): the per-run tables written inside the Kaggle kernels
(outputs/kaggle/*/lcnn-xai-*/outputs/lcnn_xai/<tag>/{per_subject,baselines}.csv, provenance.json) and the existing diffusion tables
(outputs/analysis/xai_cpu/{baselines,far,report_v10}). Tiny CPU (subject bootstrap of rank statistics on 248 rows).
Uncertainty: seeds are never pooled into one run. Per cell: per-seed values, mean, range, and a seed bootstrap interval (seeds resampled
with replacement, 4000 draws) for lcnn; diffusion has 2 seeds (range only, stated). Association contrasts use the same shared subject-resample
scheme as scripts/xai_far_assoc.py (1000 draws, rng 19, mean over seeds inside a group). Nothing is selected on conflicting or
counterfactual test data; metrics were fixed before the lcnn maps existed (declared in the task, 19 Nov).
Output: outputs/analysis/lcnn_xai/{runs.csv,family_table.csv,contrasts.csv,assoc_runs.csv,family_table.md}."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import xai_report_v10 as R10  # noqa: E402

OUT = ROOT / "outputs" / "analysis" / "lcnn_xai"
XC = ROOT / "outputs" / "analysis" / "xai_cpu"
COVS = {"E": ["E"], "E+label+S+D": ["E", "label", "S", "D"]}
B_SUBJ, B_SEED = 1000, 4000
# diffusion reference runs per cell (biased, control): baselines tables (near) and far tables
DIFF = {
    ("near_full", "biased"): [XC / "baselines" / f"diffusion_diff_full_s{s}_per_subject.csv" for s in (0, 1)],
    ("near_full", "control"): [XC / "baselines" / f"diffusion_ctrl_full_s{s}_per_subject.csv" for s in (0, 1)],
    ("far_full", "biased"): [XC / "far" / f"diffusion_far_full_s{s}_per_subject.csv" for s in (0, 1)],
    ("far_full", "control"): [XC / "far" / f"diffusion_farctrl_full_s{s}_per_subject.csv" for s in (0, 1)],
    ("near_r095", "biased"): [XC / "baselines" / f"diffusion_diff_r095_d0_s{s}_per_subject.csv" for s in (0, 1)],
    ("near_r095", "control"): [XC / "baselines" / f"diffusion_ctrl_n740_d0_s{s}_per_subject.csv" for s in (0, 1)],
}
LOC_METRICS = ("auroc", "mass", "mass_mirror", "rank_acc", "z_place_any", "auroc_D", "dens_ratio_E_over_D")


def load_lcnn():
    runs = {}
    for f in sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "lcnn-xai-*" / "outputs" / "lcnn_xai" / "*" / "provenance.json"))):
        if "smoke" in f:
            continue  # smoke output is never part of the paper
        d = Path(f).parent
        if not (d / "per_subject.csv").exists() or not (d / "baselines.csv").exists():
            continue
        prov = json.load(open(f))
        runs[prov["tag"]] = {"prov": prov, "ps": pd.read_csv(d / "per_subject.csv").set_index("name"), "bl": pd.read_csv(d / "baselines.csv").set_index("name")}
    return runs


def partial(df, idx, cov, col):
    s = df.iloc[idx]
    return R10.partial_multi(s[col].to_numpy(float), s["R"].to_numpy(float), s[COVS[cov]].to_numpy(float))


def seed_boot(vals, B=B_SEED, seed=5):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise_values(label, vals):
    v = np.asarray(vals, float)
    lo, hi = seed_boot(v)
    return {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "n_seeds": int(np.isfinite(v).sum()), "seed_boot_lo": lo, "seed_boot_hi": hi}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_lcnn()
    if not runs:
        raise SystemExit("no lcnn xai runs found under outputs/kaggle/*/lcnn-xai-*")
    rows, arows = [], []
    methods = ("ig", "igsum", "gradcam")
    for tag, r in sorted(runs.items()):
        p = r["prov"]
        bl, ps = r["bl"], r["ps"]
        row = {"family": "lcnn", "tag": tag, "cell": p["location"], "role": p["role"], "seed": p["seed"], "n": len(bl), "gap_own_scenario": p["gap_points_own_scenario"],
               "selected_epoch": p["selected_epoch"], "twin_shift_z_bias": p["twin_shift_z_bias_subjects"], "twin_shift_z_all": p["twin_shift_z_all_subjects"],
               "flip_frac_bias": p["flip_fraction_bias_subjects"], "R_sd": p["R_sd"], "ig_steps": p["ig_steps"], "median_rel_resid": p["median_rel_resid"]}
        for m in methods:
            for k in LOC_METRICS:
                c = f"model:{m}|{k}"
                if c in bl:
                    row[f"{m}|{k}"] = float(bl[c].mean())
            row[f"{m}|mass_over_mirror"] = row[f"{m}|mass"] / row[f"{m}|mass_mirror"] if row.get(f"{m}|mass_mirror", 0) > 0 else np.nan
            row[f"{m}|frac_p_place_any<0.05"] = float((bl[f"model:{m}|p_place_any"] < 0.05).mean())
        for b in ("random_smooth", "z_mag", "local_var", "shuffled_subject"):
            row[f"base:{b}|auroc"] = float(bl[f"base:{b}|auroc"].mean()); row[f"base:{b}|mass"] = float(bl[f"base:{b}|mass"].mean())
        row["ORACLE|mass"] = float(bl["ORACLE:bias_energy|mass"].mean())
        n = len(ps)
        rng = np.random.default_rng(3)
        draws = [rng.integers(0, n, n) for _ in range(B_SUBJ)]
        for col, nm in (("ig|signedmass_0.25", "ig_signedmass"), ("gradcam|signedmass_0.25", "gradcam_signedmass")):
            for cov in COVS:
                est = partial(ps, np.arange(n), cov, col)
                bs = [partial(ps, i, cov, col) for i in draws]
                arows.append({"tag": tag, "cell": p["location"], "role": p["role"], "seed": p["seed"], "map": nm, "covariates": cov, "n": n, "partial_rho": est,
                              "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))})
                row[f"assoc|{nm}|{cov}"] = est
        rows.append(row)
    runs_df = pd.DataFrame(rows)
    runs_df.round(4).to_csv(OUT / "runs.csv", index=False)
    pd.DataFrame(arows).round(4).to_csv(OUT / "assoc_runs.csv", index=False)

    # ---- diffusion reference per run (same tables as the paper)
    drows = []
    for (cell, role), files in DIFF.items():
        for s, f in enumerate(files):
            if not f.exists():
                continue
            bl = pd.read_csv(f).set_index("name")
            row = {"family": "diffusion", "cell": cell, "role": role, "seed": s, "n": len(bl)}
            for k in LOC_METRICS:
                c = f"model:native|{k}"
                if c in bl:
                    row[f"native|{k}"] = float(bl[c].mean())
            row["native|mass_over_mirror"] = row["native|mass"] / row["native|mass_mirror"]
            row["native|frac_p_place_any<0.05"] = float((bl["model:native|p_place_any"] < 0.05).mean())
            for b in ("random_smooth", "z_mag", "local_var", "shuffled_subject"):
                row[f"base:{b}|auroc"] = float(bl[f"base:{b}|auroc"].mean()); row[f"base:{b}|mass"] = float(bl[f"base:{b}|mass"].mean())
            drows.append(row)
    d_df = pd.DataFrame(drows)
    d_df.round(4).to_csv(OUT / "diffusion_reference_runs.csv", index=False)
    # diffusion association (existing tables)
    assoc = pd.read_csv(XC / "far" / "assoc.csv")
    amap = {("near_full", "biased"): "near_biased", ("near_full", "control"): "near_ctrl", ("far_full", "biased"): "far_biased", ("far_full", "control"): "far_ctrl"}
    diff_assoc = {}
    for (cell, role), g in amap.items():
        for cov in COVS:
            diff_assoc[(cell, role, cov)] = assoc[(assoc.group == g) & (assoc.covariates == cov)]["partial_rho"].to_numpy(float)
    pm = pd.read_csv(XC / "report_v10" / "partial_multi.csv")
    pm = pm[(pm.metric == "native|signedmass_0.25") & (pm.family == "diffusion") & (pm.covariates.isin(["E", "E+label+S+D"]))]
    for role, cellname in (("biased", "diff_r095_d0"), ("control", None)):
        if role == "biased":
            sel = pm[pm.cell == cellname]
            for cov in COVS:
                diff_assoc[("near_r095", "biased", cov)] = sel[sel.covariates == cov].sort_values("seed")["partial_rho"].to_numpy(float)
    cp_path = XC / "report_v10" / "control_partial.csv"
    if cp_path.exists():
        cp = pd.read_csv(cp_path)
        for cov in COVS:
            sel = cp[(cp.run.str.startswith("ctrl_n740_d0")) & (cp.covariates == cov)].sort_values("run")
            if len(sel):
                diff_assoc[("near_r095", "control", cov)] = sel["partial_rho"].to_numpy(float)

    # ---- family table: per cell and role, lcnn (mean, range, seed bootstrap) next to diffusion (mean, range, 2 seeds)
    metrics = [("auroc", "AUROC of E"), ("mass", "mass in E"), ("mass_over_mirror", "mass / mirror mass"), ("rank_acc", "rank accuracy"), ("frac_p_place_any<0.05", "share p<0.05 vs placements")]
    fam = []
    for cell in sorted(set(runs_df.cell)):
        for role in ("biased", "control"):
            sub = runs_df[(runs_df.cell == cell) & (runs_df.role == role)]
            if sub.empty:
                continue
            base = {"cell": cell, "role": role}
            for m in methods:
                for k, nm in metrics:
                    s = summarise_values(nm, sub[f"{m}|{k}"])
                    fam.append({**base, "family": "lcnn", "map": m, "metric": nm, **s})
            for k, nm in (("gap_own_scenario", "gap (points)"), ("twin_shift_z_bias", "twin shift (SD, bias subjects)"), ("twin_shift_z_all", "twin shift (SD, all subjects)"), ("flip_frac_bias", "flip fraction (bias subjects)")):
                fam.append({**base, "family": "lcnn", "map": "model", "metric": nm, **summarise_values(nm, sub[k])})
            for m, key in (("ig_signedmass", "assoc|ig_signedmass"), ("gradcam_signedmass", "assoc|gradcam_signedmass")):
                for cov in COVS:
                    fam.append({**base, "family": "lcnn", "map": m.split("_")[0], "metric": f"partial rho ({cov})", **summarise_values("a", sub[f"{key}|{cov}"])})
            dsub = d_df[(d_df.cell == cell) & (d_df.role == role)] if len(d_df) else d_df
            if len(dsub):
                for k, nm in metrics:
                    c = f"native|{k}"
                    if c in dsub:
                        v = dsub[c].to_numpy(float)
                        fam.append({**base, "family": "diffusion", "map": "native", "metric": nm, "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n_seeds": len(v), "seed_boot_lo": np.nan, "seed_boot_hi": np.nan})
            for cov in COVS:
                v = diff_assoc.get((cell, role, cov))
                if v is not None and len(v):
                    fam.append({**base, "family": "diffusion", "map": "native", "metric": f"partial rho ({cov})", "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n_seeds": len(v), "seed_boot_lo": np.nan, "seed_boot_hi": np.nan})
    fam_df = pd.DataFrame(fam)
    fam_df.round(4).to_csv(OUT / "family_table.csv", index=False)

    # ---- contrasts: biased minus control per cell, lcnn, seed bootstrap (groups resampled independently) and subject-shared bootstrap for association
    con = []
    for cell in sorted(set(runs_df.cell)):
        bsub = runs_df[(runs_df.cell == cell) & (runs_df.role == "biased")]
        csub = runs_df[(runs_df.cell == cell) & (runs_df.role == "control")]
        if bsub.empty or csub.empty:
            continue
        rng = np.random.default_rng(11)
        cols = {f"{m}|{k}": f"{m} {k}" for m in methods for k in ("auroc", "mass", "mass_over_mirror")}
        cols.update({"twin_shift_z_bias": "twin shift (SD)", "gap_own_scenario": "gap (points)"})
        for c, nm in cols.items():
            vb, vc = bsub[c].to_numpy(float), csub[c].to_numpy(float)
            bs = [vb[rng.integers(0, len(vb), len(vb))].mean() - vc[rng.integers(0, len(vc), len(vc))].mean() for _ in range(B_SEED)]
            con.append({"family": "lcnn", "cell": cell, "statistic": nm, "contrast": "biased - control (seed bootstrap)", "estimate": float(vb.mean() - vc.mean()),
                        "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "n_seeds_biased": len(vb), "n_seeds_control": len(vc)})
    # association contrasts with shared subject resamples (mean over seeds inside a group; subjects common to all runs, all 248)
    groups = {}
    for tag, r in runs.items():
        groups.setdefault((r["prov"]["location"], r["prov"]["role"]), []).append(r["ps"])
    if groups:
        common = sorted(set.intersection(*[set(d.index) for g in groups.values() for d in g]))
        n = len(common)
        rng = np.random.default_rng(19)
        draws = [rng.integers(0, n, n) for _ in range(B_SUBJ)]
        idx_all = np.arange(n)
        gtabs = {k: [d.loc[common] for d in v] for k, v in groups.items()}

        def gstat(key, cov, idx, col):
            return float(np.mean([partial(t, idx, cov, col) for t in gtabs[key]]))

        for col, nm in (("ig|signedmass_0.25", "ig"), ("gradcam|signedmass_0.25", "gradcam")):
            for cov in COVS:
                pt, bs = {}, {}
                for key in gtabs:
                    pt[key] = gstat(key, cov, idx_all, col)
                    bs[key] = np.array([gstat(key, cov, i, col) for i in draws])
                cells = sorted({k[0] for k in gtabs})
                diffs = {}
                for c in cells:
                    if (c, "biased") in pt and (c, "control") in pt:
                        diffs[c] = (pt[(c, "biased")] - pt[(c, "control")], bs[(c, "biased")] - bs[(c, "control")])
                        con.append({"family": "lcnn", "cell": c, "statistic": f"partial rho {nm} ({cov})", "contrast": "biased - control (subject bootstrap)", "estimate": diffs[c][0],
                                    "lo": float(np.percentile(diffs[c][1], 2.5)), "hi": float(np.percentile(diffs[c][1], 97.5)), "n_seeds_biased": len(gtabs[(c, 'biased')]), "n_seeds_control": len(gtabs[(c, 'control')])})
                if "far_full" in diffs and "near_full" in diffs:
                    e = diffs["far_full"][0] - diffs["near_full"][0]
                    bb = diffs["far_full"][1] - diffs["near_full"][1]
                    con.append({"family": "lcnn", "cell": "far - near", "statistic": f"partial rho {nm} ({cov})", "contrast": "DiD (far biased-control) - (near biased-control)", "estimate": e,
                                "lo": float(np.percentile(bb, 2.5)), "hi": float(np.percentile(bb, 97.5)), "n_seeds_biased": np.nan, "n_seeds_control": np.nan})
                if ("far_full", "control") in pt and ("near_full", "control") in pt:
                    e = pt[("far_full", "control")] - pt[("near_full", "control")]
                    bb = bs[("far_full", "control")] - bs[("near_full", "control")]
                    con.append({"family": "lcnn", "cell": "far - near", "statistic": f"partial rho {nm} ({cov})", "contrast": "control far - control near (the same no-bias checkpoints, identical training, scored on far and on near images)", "estimate": e,
                                "lo": float(np.percentile(bb, 2.5)), "hi": float(np.percentile(bb, 97.5)), "n_seeds_biased": np.nan, "n_seeds_control": np.nan})
    # diffusion contrasts as already computed in the paper pipeline
    dc = pd.read_csv(XC / "far" / "contrasts.csv")
    for _, r in dc.iterrows():
        con.append({"family": "diffusion", "cell": "far/near (2 seeds)", "statistic": r["statistic"], "contrast": r["contrast"], "estimate": r["estimate"], "lo": r["lo"], "hi": r["hi"],
                    "n_seeds_biased": 2, "n_seeds_control": 2})
    pd.DataFrame(con).round(4).to_csv(OUT / "contrasts.csv", index=False)

    # ---- markdown
    def fmt(r):
        return f"{r['mean']:.3f} [{r['min']:.3f}, {r['max']:.3f}] (k={r['n_seeds']})"
    lines = ["# Family comparison on the identical latent grid (lcnn vs diffusion), 248 bias subjects", "",
             "Cells show seed mean [min, max] (k seeds). lcnn: seed-level bootstrap intervals are in family_table.csv; diffusion has 2 seeds (range only).", "", "```"]
    show = fam_df[fam_df.metric.isin(["AUROC of E", "mass in E", "mass / mirror mass", "partial rho (E)", "partial rho (E+label+S+D)", "gap (points)", "twin shift (SD, bias subjects)"])]
    for (cell, role), g in show.groupby(["cell", "role"]):
        lines.append(f"{cell} {role}")
        for _, r in g.iterrows():
            lines.append(f"  {r['family']:9s} {r['map']:8s} {r['metric']:34s} {fmt(r)}")
    lines += ["```", "", "Contrasts (biased minus control, lcnn; diffusion rows copied from outputs/analysis/xai_cpu/far/contrasts.csv):", "", "```",
              pd.DataFrame(con).round(3).to_string(index=False), "```"]
    (OUT / "family_table.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
