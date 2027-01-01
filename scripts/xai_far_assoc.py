"""Far_bias explanation audit, part 2 (19 Nov, post hoc, declared before looking): association of the signed attribution mass in the bias support with
reliance R (partial Spearman, same statistic and covariates as scripts/control_partial.py), the patching and randomisation checks, and paired subject-bootstrap
contrasts that test the claims instead of describing them:
 C1 far: association and localisation of biased models minus matched no-bias controls (same subjects, seeds averaged, 1000 shared subject resamples);
 C2 near: the same contrast at the near full split;
 C3 difference in differences C1 - C2 (does the audit separate biased from control models more at far than at near?);
 C4 control location effect: the SAME no-bias checkpoints scored on near and on far images (a model that never saw the bias).
Runs: biased near diff_full_s0/s1 (xai2-s*), near controls ctrl_full_s0/s1 (xai-g1), far far_full_s0/s1 and farctrl_full_s0/s1 (xai-far).
Output outputs/analysis/xai_cpu/far/{assoc,contrasts,patch_sanity}.csv. CPU, minutes."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import xai_metrics as X  # noqa: E402
import xai_report_v10 as R10  # noqa: E402

OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "far"
B = 1000
MODELS = {"near_biased": ["diff_full_s0", "diff_full_s1"], "near_ctrl": ["ctrl_full_s0", "ctrl_full_s1"],
          "far_biased": ["far_full_s0", "far_full_s1"], "far_ctrl": ["farctrl_full_s0", "farctrl_full_s1"]}
COVS = {"E": ["E"], "E+label+S+D": ["E", "label", "S", "D"]}


def table(b):
    df = X.per_subject_table(b).reset_index()
    df["E"] = df["name"].map(dict(zip(b["names"], b["E"].reshape(len(b["names"]), -1).sum(1))))
    sd = np.array([R10.parse_name(n) for n in df["name"]])
    df["S"], df["D"] = sd[:, 0], sd[:, 1]
    return df.set_index("name")


def pr(df, idx, cov):
    s = df.iloc[idx]
    return R10.partial_multi(s["native|signedmass_0.25"].to_numpy(float), s["R"].to_numpy(float), s[COVS[cov]].to_numpy(float))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundles = {b["tag"]: b for b in X.load_bundles(False, controls=True, pats=["xai2-s*", "xai-g1", "xai-far"])}
    tabs = {t: table(bundles[t]) for g in MODELS.values() for t in g}
    common = sorted(set.intersection(*[set(d.index) for d in tabs.values()]))
    tabs = {t: d.loc[common] for t, d in tabs.items()}
    n = len(common)
    print("common bias subjects", n, flush=True)
    rng = np.random.default_rng(19)
    draws = [rng.integers(0, n, n) for _ in range(B)]
    allidx = np.arange(n)
    loc = "native|auroc_0.25" if "native|auroc_0.25" in tabs["far_full_s0"].columns else "native|auroc_0.1"
    rows = []
    # per-model point estimates and CIs
    for g, tags in MODELS.items():
        for t in tags:
            for cov in COVS:
                est = pr(tabs[t], allidx, cov)
                bs = [pr(tabs[t], i, cov) for i in draws]
                rows.append({"group": g, "run": t, "covariates": cov, "n": n, "partial_rho": est, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    pd.DataFrame(rows).round(4).to_csv(OUT / "assoc.csv", index=False)
    print(pd.DataFrame(rows).pivot_table(index=["group", "run"], columns="covariates", values="partial_rho").round(2).to_string(), flush=True)

    def stat(group, cov, idx):
        return float(np.mean([pr(tabs[t], idx, cov) for t in MODELS[group]]))

    def locstat(group, idx):
        return float(np.mean([tabs[t].iloc[idx][loc].mean() for t in MODELS[group]]))

    out = []
    for cov in COVS:
        pt = {g: stat(g, cov, allidx) for g in MODELS}
        bs = {g: np.array([stat(g, cov, i) for i in draws]) for g in MODELS}
        for name, f in (("C1 far biased - far control", lambda d: d["far_biased"] - d["far_ctrl"]),
                        ("C2 near biased - near control", lambda d: d["near_biased"] - d["near_ctrl"]),
                        ("C3 DiD (C1 - C2)", lambda d: (d["far_biased"] - d["far_ctrl"]) - (d["near_biased"] - d["near_ctrl"])),
                        ("C4 control far - control near", lambda d: d["far_ctrl"] - d["near_ctrl"])):
            est = f(pt); b_ = f(bs)
            out.append({"statistic": f"partial rho ({cov})", "contrast": name, "estimate": est, "lo": np.percentile(b_, 2.5), "hi": np.percentile(b_, 97.5)})
    pt = {g: locstat(g, allidx) for g in MODELS}
    bs = {g: np.array([locstat(g, i) for i in draws]) for g in MODELS}
    for name, f in (("C1 far biased - far control", lambda d: d["far_biased"] - d["far_ctrl"]), ("C2 near biased - near control", lambda d: d["near_biased"] - d["near_ctrl"]),
                    ("C3 DiD (C1 - C2)", lambda d: (d["far_biased"] - d["far_ctrl"]) - (d["near_biased"] - d["near_ctrl"])),
                    ("C4 control far - control near", lambda d: d["far_ctrl"] - d["near_ctrl"])):
        out.append({"statistic": f"mean {loc}", "contrast": name, "estimate": f(pt), "lo": np.percentile(f(bs), 2.5), "hi": np.percentile(f(bs), 97.5)})
    c = pd.DataFrame(out).round(3); c.to_csv(OUT / "contrasts.csv", index=False)
    print(c.to_string(index=False), flush=True)
    # patching recovery and randomisation, far models
    pc = [c_ for c_ in tabs["far_full_s0"].columns if c_.startswith("patch|") and c_.endswith("|recovery")]
    prow = []
    for g in ("far_biased", "far_ctrl", "near_biased", "near_ctrl"):
        for t in MODELS[g]:
            r = {"group": g, "run": t}; r.update({c_.replace("patch|", "").replace("|recovery", ""): tabs[t][c_].mean() for c_ in pc})
            st = X.sanity_table(bundles[t]); r["random_median_abs_spearman"] = float(st["median_abs_spearman"].iloc[-1]) if len(st) else np.nan
            prow.append(r)
    p = pd.DataFrame(prow); p.round(3).to_csv(OUT / "patch_sanity.csv", index=False)
    print(p.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
