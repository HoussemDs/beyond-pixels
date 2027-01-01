"""Confound test for the association (19 Nov, post hoc): do the signed attribution mass in E and the reliance R simply scale with how much the image
differs from its twin? Adds the per-subject bias amplitude as covariates: E_in (own-minus-twin latent energy inside the subject's support mask, blocks above 25% of its
peak) and E_out (the rest), separately and together, on all eight runs (near/far, biased/control). Same statistic as scripts/xai_far_assoc.py. 500 bootstrap draws.
Output outputs/analysis/xai_cpu/far/confound.csv and confound_contrasts.csv. CPU, minutes."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import xai_metrics as X  # noqa: E402
import xai_report_v10 as R10  # noqa: E402

OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "far"
B = 500
MODELS = {"near_biased": ["diff_full_s0", "diff_full_s1"], "near_ctrl": ["ctrl_full_s0", "ctrl_full_s1"],
          "far_biased": ["far_full_s0", "far_full_s1"], "far_ctrl": ["farctrl_full_s0", "farctrl_full_s1"]}
COVS = {"E_total": ["E"], "E_in": ["Ein"], "E_in+E_out": ["Ein", "Eout"], "E_in+E_out+label+S+D": ["Ein", "Eout", "label", "S", "D"]}


def table(b):
    df = X.per_subject_table(b).reset_index()
    E = b["E"].reshape(len(b["names"]), -1).astype(float)
    thr = 0.25 * E.max(1, keepdims=True)
    tot = E.sum(1); ein = np.where(E >= thr, E, 0.0).sum(1)
    mp = dict(zip(b["names"], zip(tot, ein, tot - ein)))
    df["E"] = df["name"].map(lambda n: mp[n][0]); df["Ein"] = df["name"].map(lambda n: mp[n][1]); df["Eout"] = df["name"].map(lambda n: mp[n][2])
    sd = np.array([R10.parse_name(n) for n in df["name"]]); df["S"], df["D"] = sd[:, 0], sd[:, 1]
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
    n = len(common); rng = np.random.default_rng(23)
    draws = [rng.integers(0, n, n) for _ in range(B)]; allidx = np.arange(n)
    rows = []
    for g, tags in MODELS.items():
        for t in tags:
            d = tabs[t]
            row = {"group": g, "run": t, "R_sd": float(d["R"].std()), "corr_rank_R_Ein": float(d["R"].rank().corr(d["Ein"].rank())), "corr_rank_mass_Ein": float(d["native|signedmass_0.25"].rank().corr(d["Ein"].rank()))}
            for cov in COVS:
                row[cov] = pr(d, allidx, cov)
            rows.append(row)
    pd.DataFrame(rows).round(3).to_csv(OUT / "confound.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    out = []
    for cov in COVS:
        pt = {g: float(np.mean([pr(tabs[t], allidx, cov) for t in MODELS[g]])) for g in MODELS}
        bs = {g: np.array([np.mean([pr(tabs[t], i, cov) for t in MODELS[g]]) for i in draws]) for g in MODELS}
        for name, f in (("C1 far biased - far control", lambda d: d["far_biased"] - d["far_ctrl"]), ("C2 near biased - near control", lambda d: d["near_biased"] - d["near_ctrl"]),
                        ("C3 DiD", lambda d: (d["far_biased"] - d["far_ctrl"]) - (d["near_biased"] - d["near_ctrl"])), ("C4 control far - near", lambda d: d["far_ctrl"] - d["near_ctrl"])):
            out.append({"covariates": cov, "contrast": name, "estimate": f(pt), "lo": np.percentile(f(bs), 2.5), "hi": np.percentile(f(bs), 97.5)})
    c = pd.DataFrame(out).round(3); c.to_csv(OUT / "confound_contrasts.csv", index=False)
    print(c.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
