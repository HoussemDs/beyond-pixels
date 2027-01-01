"""Why does the explanation-reliance association appear in models trained without the bias? (CPU, 18 Nov; a few minutes.)
Hypothesis H1: the map explains score_own, and R = score_own - score_twin contains score_own, so the signed mass in the bias support correlates with R
mechanically (the twin score of a bias-agnostic model barely moves). Tests, per run, partial Spearman of the signed mass x (threshold 0.25) with R:
  base   given E (as in the paper)
  +twin  given E and the twin score (removes variation of R that comes from the twin)
  own    rho of x with score_own given E (the part of R that x is a component of) and with the twin score given E
  other  x replaced by the signed mass of ANOTHER subject's map inside this subject's bias support (mean over 20 random pairings), given E
Subject bootstrap 95% intervals (500 draws). Output outputs/analysis/xai_cpu/report_v10/association_mechanism.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import xai_metrics as X  # noqa: E402
import xai_report_v10 as R10  # noqa: E402

OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "report_v10"


def ci(fn, n, rng, B=500):
    bs = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    rng = np.random.default_rng(5)
    rows = []
    ref = None
    bundles = X.load_bundles(False, controls=True)
    ref = next((set(b["names"]) for b in bundles if b["tag"].startswith("cnn_ctrl_")), None)
    for b in bundles:
        if b["family"] == "cnn" and ref is None:
            continue
        df = X.per_subject_table(b).reset_index()
        idx = {n: i for i, n in enumerate(b["names"])}
        keep = [i for i, n in enumerate(df["name"]) if b["family"] == "diffusion" or n in ref]
        df = df.iloc[keep].reset_index(drop=True)
        ii = np.array([idx[n] for n in df["name"]])
        col = "native|signedmass_0.25" if b["family"] == "diffusion" else "ig|signedmass_0.25"
        mth = "native" if b["family"] == "diffusion" else "ig"
        E = b["E"].reshape(len(b["names"]), -1)
        Es = E[ii].sum(1)
        x = df[col].to_numpy(float); R = df["R"].to_numpy(float)
        so = b["score_own"][ii].astype(float); st = so - R
        # other subject's map on this subject's mask
        masks, brains = [], []
        for n, i in zip(df["name"], ii):
            br = X.BRAIN[X.BRAIN_ROW[n]]
            e = np.where(br, E[i], 0.0)
            masks.append((e >= 0.25 * e.max()) & br); brains.append(br)
        M = b["methods"][mth]
        xo = np.zeros(len(df))
        for _ in range(20):
            perm = rng.permutation(len(df))
            for k in range(len(df)):
                j = ii[perm[k]]
                if j == ii[k]:
                    j = ii[(perm[k] + 1) % len(df)]
                xo[k] += M[j][masks[k].ravel() if masks[k].ndim == 1 else masks[k]].sum() if False else M[j].reshape(masks[k].shape)[masks[k]].sum()
        xo /= 20
        tests = {
            "base: x vs R | E": (x, R, np.c_[Es]),
            "+twin: x vs R | E, twin score": (x, R, np.c_[Es, st]),
            "x vs own score | E": (x, so, np.c_[Es]),
            "x vs twin score | E": (x, st, np.c_[Es]),
            "other subject's map vs R | E": (xo, R, np.c_[Es]),
        }
        for k, (a, y, Z) in tests.items():
            est = R10.partial_multi(a, y, Z)
            lo, hi = ci(lambda s: R10.partial_multi(a[s], y[s], Z[s]), len(a), rng)
            rows.append({"run": b["tag"], "family": b["family"], "test": k, "n": len(a), "rho": est, "lo": lo, "hi": hi})
        print(b["tag"], [round(r["rho"], 2) for r in rows[-5:]], flush=True)
    d = pd.DataFrame(rows); d.round(3).to_csv(OUT / "association_mechanism.csv", index=False)
    print(d.pivot_table(index="run", columns="test", values="rho").round(2).to_string())


if __name__ == "__main__":
    main()
