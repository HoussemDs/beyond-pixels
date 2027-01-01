"""XAI metric bank on saved raw maps (CPU only): localization, causal reliance, counterfactual patching faithfulness, sanity
checks and the metric meta-evaluation (RQ2 to RQ5 and RQ9; plan sections 6, 6b, 6c). Inputs are the outputs of the XAI v2 kernels
(`outputs/kaggle/<acct>/xai2-s*/outputs/xai_<tag>/{diffusion_maps,cnn_maps}.npz`, patch.npz, sanity.npz). Ground truth:
  * causal reliance R_i = score(own image) - score(paired no_bias image) in the model's own margin units, subjects with the bias
    only (bias_label 0 subjects have identical images: R = 0 by construction, a built-in null);
  * exact bias support E_i on the 22x27x20 grid (squared difference own vs paired), not the approximate thresholded M_B.
Mask for a subject at threshold q: blocks with E >= q * max(E); q in (0.1, 0.25, 0.5) (sensitivity).
Nothing here selects or tunes on conflicting or counterfactual test data; metrics are fixed in this file, declared in the
analysis plan. Usage: .venv/bin/python scripts/xai_metrics.py [--legacy] [--boot 500]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "xai"
QS = (0.1, 0.25, 0.5)
LEVELS = (2, 4, 8, 16, 32, 64, 128)


def auroc(score, mask):
    """AUROC of score against a boolean mask (rank based, ties averaged)."""
    n1 = int(mask.sum())
    n0 = mask.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[mask].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gini(a):
    a = np.sort(np.abs(a.ravel()))
    n = a.size
    s = a.sum()
    return float((2 * np.arange(1, n + 1) - n - 1).dot(a) / (n * s)) if s > 0 else np.nan


_BR = np.load(ROOT / "data" / "masks" / "brain_grid_test.npz", allow_pickle=True)
BRAIN = _BR["brain"].reshape(len(_BR["names"]), -1)
BRAIN_ROW = {str(n): i for i, n in enumerate(_BR["names"])}


def subject_metrics(maps, E, brain):
    """maps: dict method -> dict(signed=(G,), abs=(G,)) for one subject; E: (G,); brain: (G,) bool. Everything is computed on
    BRAIN blocks only (the bias support is inside the brain; empty background must not inflate localization)."""
    row = {"brain_blocks": int(brain.sum())}
    E = np.where(brain, E, 0.0)
    maps = {m: {"signed": v["signed"][brain], "abs": v["abs"][brain]} for m, v in maps.items()}
    E, brain_E = E[brain], E
    for q in QS:
        mask = E >= q * E.max()
        row[f"mask_blocks_{q}"] = int(mask.sum())
        for mth, m in maps.items():
            a, ab = m["signed"], m["abs"]
            row[f"{mth}|auroc_{q}"] = auroc(ab, mask)
            tot = ab.sum()
            row[f"{mth}|mass_{q}"] = float(ab[mask].sum() / tot) if tot > 0 else np.nan
            row[f"{mth}|signedmass_{q}"] = float(a[mask].sum())
            k = int(mask.sum())
            top = np.argpartition(-ab, k - 1)[:k] if k < ab.size else np.arange(ab.size)
            row[f"{mth}|topk_{q}"] = float(mask[top].mean())
    for mth, m in maps.items():
        row[f"{mth}|gini"] = gini(m["abs"])
    return row


def recovery(curve, s_own, s_pair):
    """Fraction of the causal effect recovered after patching k blocks, averaged over log2(k) levels (area, 0..1)."""
    d = s_pair - s_own
    if abs(d) < 1e-6:
        return np.nan
    eff = (np.asarray(curve) - s_own) / d
    x = np.log2(LEVELS)
    return float(np.trapezoid(eff, x) / (x[-1] - x[0]))


def bundle_diffusion(d, patch, sanity, tag):
    names = [str(n) for n in d["names"]]
    N = len(names)
    own, pair = d["own"].astype(np.float32), d["paired"].astype(np.float32)
    nb = own.shape[1]
    ov = own.mean(1).reshape(N, -1)
    q = max(1, nb // 4)
    methods = {"native": ov, "native_low": own[:, :q].mean(1).reshape(N, -1), "native_high": own[:, -q:].mean(1).reshape(N, -1),
               "native_causaldiff": (own.mean(1) - pair.mean(1)).reshape(N, -1)}
    R = d["score_own"] - d["score_paired"]
    E = d["bias_energy"].reshape(N, -1) if "bias_energy" in d.files else None
    return {"family": "diffusion", "tag": tag, "names": names, "labels": d["labels"], "bias": d["bias"], "R": R.astype(np.float64),
            "methods": methods, "E": E, "patch": patch, "sanity": sanity, "score_own": d["score_own"]}


def bundle_cnn(d, patch_unused, sanity, tag):
    names = [str(n) for n in d["names"]]
    N = len(names)
    methods = {"ig": d["ig_own"].astype(np.float32).reshape(N, -1), "gradcam": d["cam_own"].astype(np.float32).reshape(N, -1)}
    abs_over = {"ig": d["abs_own"].astype(np.float32).reshape(N, -1)}
    R = d["fx_own"] - d["fx_paired"]
    return {"family": "cnn", "tag": tag, "names": names, "labels": d["labels"], "bias": d["bias"], "R": R.astype(np.float64),
            "methods": methods, "abs_over": abs_over, "E": d["bias_energy"].reshape(N, -1),
            "patch": {"curves": d["patch"], "conds": [str(c) for c in d["conds"]], "s_own": d["fx_own"], "s_pair": d["fx_paired"],
                      "subjects": np.arange(N)}, "sanity": sanity, "score_own": d["fx_own"]}


def per_subject_table(b):
    rows = []
    N = len(b["names"])
    for i in range(N):
        if b["bias"][i] != 1 or b["E"] is None:
            continue
        maps = {m: {"signed": v[i], "abs": b.get("abs_over", {}).get(m, np.abs(v))[i] if m in b.get("abs_over", {}) else np.abs(v[i])}
                for m, v in b["methods"].items()}
        for m in list(maps):
            if m in b.get("abs_over", {}):
                maps[m]["abs"] = b["abs_over"][m][i]
        r = {"name": b["names"][i], "label": int(b["labels"][i]), "bias": 1, "R": b["R"][i], "aligned": int(b["labels"][i] == 1)}
        r.update(subject_metrics(maps, b["E"][i], BRAIN[BRAIN_ROW[b["names"][i]]]))
        rows.append(r)
    df = pd.DataFrame(rows).set_index("name")
    # patching faithfulness (per subject): recovery area per condition, excess over the random order
    p = b["patch"]
    if p is not None:
        conds = [str(c) for c in p["conds"]]
        pos = {n: j for j, n in enumerate(b["names"])}
        for si, subj in enumerate(p["subjects"]):
            nm = b["names"][int(subj)]
            if nm not in df.index:
                continue
            s_o = float(p["s_own"][si] if len(p["s_own"]) == len(p["subjects"]) else p["s_own"][int(subj)])
            s_p = float(p["s_pair"][si] if len(p["s_pair"]) == len(p["subjects"]) else p["s_pair"][int(subj)])
            rec = {c: recovery(p["curves"][si][k], s_o, s_p) for k, c in enumerate(conds)}
            for c, v in rec.items():
                df.loc[nm, f"patch|{c}|recovery"] = v
            for c in conds:
                if c != "random":
                    df.loc[nm, f"patch|{c}|excess"] = rec[c] - rec["random"]
    return df


def meta_eval(df, nboot, rng):
    """Kendall tau and AUROC (flag subjects with reliance above the median) of every metric versus causal reliance R,
    cluster bootstrap over subjects. Only subjects with the bias (R defined)."""
    out = []
    R = df["R"].to_numpy()
    high = R > np.median(R)
    cols = [c for c in df.columns if "|" in c and not c.startswith("mask_blocks")]
    n = len(df)
    for c in cols:
        x = df[c].to_numpy(dtype=float)
        ok = np.isfinite(x)
        if ok.sum() < 20 or np.nanstd(x) == 0:
            continue
        tau = kendalltau(x[ok], R[ok]).statistic
        auc = auroc(x[ok], high[ok]) if high[ok].any() and (~high[ok]).any() else np.nan
        ts = []
        for _ in range(nboot):
            i = rng.integers(0, n, n)
            xi, Ri = x[i], R[i]
            oki = np.isfinite(xi)
            if oki.sum() > 10 and np.std(xi[oki]) > 0:
                ts.append(kendalltau(xi[oki], Ri[oki]).statistic)
        lo, hi = np.percentile(ts, [2.5, 97.5]) if ts else (np.nan, np.nan)
        out.append({"metric": c, "n": int(ok.sum()), "tau": tau, "tau_lo": lo, "tau_hi": hi, "auroc_high_reliance": auc})
    return pd.DataFrame(out)


def sanity_table(b):
    s = b["sanity"]
    if s is None:
        return None
    rows = []
    if b["family"] == "cnn":
        idx = s["idx"]
        base = {"ig": b["methods"]["ig"], "gradcam": b["methods"]["gradcam"]}
        pos = {int(j): k for k, j in enumerate(b.get("idx", []))} if "idx" in b else None
        for meth, key in (("ig", "ig"), ("gradcam", "cam")):
            arr = s[key].astype(np.float32)  # (levels, n, D, H, W)
            for li, lev in enumerate(s["levels"]):
                sims = []
                for k in range(arr.shape[1]):
                    ref = base[meth][k]  # first sanity subjects are the first subset subjects, same order as the maps
                    m = BRAIN[BRAIN_ROW[b["names"][k]]]  # brain blocks only (17 Nov fix: background inflated the similarity to 0.95)
                    sims.append(spearmanr(np.abs(arr[li, k]).ravel()[m], np.abs(ref)[m]).statistic)
                rows.append({"method": meth, "randomised_upto": str(lev), "median_abs_spearman": float(np.nanmedian(sims))})
    else:
        arr = s["rand_overall"].astype(np.float32)
        ref = b["methods"]["native"]
        sub = s["idx"]
        sims = []
        for k, j in enumerate(sub):
            m = BRAIN[BRAIN_ROW[b["names"][int(j)]]]  # brain blocks only
            sims.append(spearmanr(np.abs(arr[k]).ravel()[m], np.abs(ref[int(j)])[m]).statistic)
        rows.append({"method": "native", "randomised_upto": "all", "median_abs_spearman": float(np.nanmedian(sims))})
    return pd.DataFrame(rows)


class Z(dict):
    @property
    def files(self):
        return list(self.keys())


def load_bundles(legacy, controls=False, pats=None):
    pats = pats if pats is not None else ["xai2-s*"] + (["xai-s[0-9]"] if legacy else []) + (["xai-g[124]"] if controls else [])  # g1/g2: matched no_bias controls and replication (17 Nov)
    out = []
    for pat in pats:
        for f in sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / pat / "outputs" / "xai_*" / "*_maps.npz"))):  # glob, not [0-9]: seeds >= 10
            f = Path(f)
            tag = f.parent.name.replace("xai_", "")
            d = np.load(f, allow_pickle=True)
            patch = sanity = None
            if (f.parent / "patch.npz").exists():
                z = np.load(f.parent / "patch.npz", allow_pickle=True)
                patch = {"curves": z["curves"], "conds": z["conds"], "subjects": z["subjects"], "s_own": z["score_own32"],
                         "s_pair": z["score_paired32"]}
            if (f.parent / "sanity.npz").exists():
                sanity = dict(np.load(f.parent / "sanity.npz", allow_pickle=True))
            d = Z({k: d[k] for k in d.files})
            if f.name.startswith("diffusion"):
                if "bias_energy" not in d:  # legacy 13:05 file: exact latent energy from the local latents
                    import torch
                    lat = ROOT / "data" / "latents"
                    x = torch.load(lat / "near_bias_test.pt", weights_only=False)["latents"].float()
                    ld = torch.load(lat / "near_bias_test.pt", weights_only=False)
                    assert [str(n) for n in ld["filenames"]] == [str(n) for n in d["names"]], "latent order differs from the map order"
                    y = torch.load(lat / "no_bias_test.pt", weights_only=False)["latents"].float()
                    d["bias_energy"] = ((x - y) ** 2).sum(1).numpy()
                out.append(bundle_diffusion(d, patch, sanity, tag + ("_legacy" if "xai-s" in str(f) and "xai2" not in str(f) else "")))
            else:
                out.append(bundle_cnn(d, None, sanity, tag))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", action="store_true", help="also read the 13:05 diffusion-only outputs (development)")
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    summ = []
    for b in load_bundles(a.legacy):
        name = f"{b['family']}_{b['tag']}"
        df = per_subject_table(b)
        df.to_csv(OUT / f"{name}_per_subject.csv")
        me = meta_eval(df, a.boot, rng)
        me.to_csv(OUT / f"{name}_meta_eval.csv", index=False)
        st = sanity_table(b)
        if st is not None:
            st.to_csv(OUT / f"{name}_sanity.csv", index=False)
        conf = df[df["aligned"] == 0]
        summ.append({"run": name, "n_bias_subjects": len(df), "R_mean": df["R"].mean(), "R_sd": df["R"].std(),
                     "R_mean_conflicting": conf["R"].mean() if len(conf) else np.nan,
                     **{f"{m}|auroc_0.25": df[f"{m}|auroc_0.25"].mean() for m in b["methods"]},
                     **{f"{m}|mass_0.25": df[f"{m}|mass_0.25"].mean() for m in b["methods"]}})
        best = me.reindex(me["tau"].abs().sort_values(ascending=False).index).head(8)
        print(f"== {name}: {len(df)} bias subjects, R mean {df['R'].mean():.3f}")
        print(best[["metric", "tau", "tau_lo", "tau_hi", "auroc_high_reliance"]].round(2).to_string(index=False))
    pd.DataFrame(summ).round(3).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
