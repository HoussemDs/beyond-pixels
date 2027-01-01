"""Far-location CNN negative control: biased cnn_far_s{0,1} minus matched no_bias cnn_farctrl_s{0,1}, both scored on the far_bias test images.
Reads outputs/analysis/xai_cpu/far_cnn/<run>_per_subject.csv (scripts/xai_far_cnn_audit.py). Paired over the common bias subjects (the pre-declared
first 80 of the controls), subject bootstrap 95 percent interval via xai_controls.boot_mean_diff (2000 draws). Pooled row: per-subject difference
averaged over the available seed pairs, then the same subject bootstrap. Twin shift (mean(fx_own - fx_paired) / SD(fx_paired), bias subjects,
biased restricted to the control subjects like xai_controls.cnn_twin_shift) with a subject bootstrap interval. Missing runs are skipped.
Output: outputs/analysis/xai_cpu/far_cnn/{paired_diff.csv,twin_shift.csv,summary.md}."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from xai_controls import METRICS, boot_mean_diff

D = ROOT / "outputs" / "analysis" / "xai_cpu" / "far_cnn"
PAIRS = [(f"cnn_cnn_far_s{i}", f"cnn_cnn_farctrl_s{i}") for i in range(4)]
MAPS = ("model:ig", "model:gradcam")


def load(n):
    f = D / f"{n}_per_subject.csv"
    return pd.read_csv(f, index_col=0) if f.exists() else None


def row_for(label_b, label_c, m, d_b, d_c):
    """d_b, d_c: dict metric -> Series over common subjects (already aligned)."""
    r = {"biased": label_b, "control": label_c, "map": m, "n_common": len(next(iter(d_b.values())))}
    for k in METRICS:
        r[f"{k}_biased"], r[f"{k}_control"] = float(d_b[k].mean()), float(d_c[k].mean())
        r[f"{k}_diff"], r[f"{k}_lo"], r[f"{k}_hi"], _ = boot_mean_diff(d_b[k], d_c[k])
    mb = d_b["mass"] / d_b["mass_mirror"].replace(0, np.nan)
    mc = d_c["mass"] / d_c["mass_mirror"].replace(0, np.nan)
    r["mass_over_mirror_biased"], r["mass_over_mirror_control"] = float(np.nanmedian(mb)), float(np.nanmedian(mc))
    return r


def paired():
    rows, per_seed = [], {m: [] for m in MAPS}
    for b, c in PAIRS:
        db, dc = load(b), load(c)
        if db is None or dc is None:
            print("missing", b if db is None else c, "- pair skipped"); continue
        common = db.index.intersection(dc.index)
        for m in MAPS:
            vb = {k: db.loc[common, f"{m}|{k}"] for k in METRICS}; vc = {k: dc.loc[common, f"{m}|{k}"] for k in METRICS}
            rows.append(row_for(b, c, m, vb, vc))
            per_seed[m].append((vb, vc))
    for m in MAPS:  # pooled: per-subject mean over seeds, subjects common to all available pairs
        ps = per_seed[m]
        if len(ps) < 2:
            continue
        idx = ps[0][0]["mass"].index
        for vb, vc in ps[1:]:
            idx = idx.intersection(vb["mass"].index)
        vb = {k: pd.concat([p[0][k].loc[idx] for p in ps], axis=1).mean(1) for k in METRICS}
        vc = {k: pd.concat([p[1][k].loc[idx] for p in ps], axis=1).mean(1) for k in METRICS}
        rows.append(row_for(f"POOLED_{len(ps)}seeds_far", f"POOLED_{len(ps)}seeds_farctrl", m, vb, vc))
    return pd.DataFrame(rows)


def twin_shift():
    """CNN far twin shift in SD units (bias subjects). Biased runs are restricted to the subjects of the control runs."""
    fs = sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai-cnnfar-*" / "outputs" / "xai_cnn_far*_s*" / "cnn_maps.npz")))
    ref = None
    for f in fs:
        if "farctrl" in f:
            ref = set(str(n) for n in np.load(f, allow_pickle=True)["names"]); break
    out = []
    for f in fs:
        d = np.load(f, allow_pickle=True)
        keep = np.array([(str(n) in ref) if ref else True for n in d["names"]]) & (d["bias"] == 1)
        so, sp = d["fx_own"][keep].astype(float), d["fx_paired"][keep].astype(float)
        if keep.sum() < 3:
            continue
        sd = sp.std()
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(so), len(so))
            bs.append((so[i] - sp[i]).mean() / sp[i].std())
        out.append({"run": Path(f).parent.name.replace("xai_", ""), "n": int(keep.sum()), "twin_shift_z": float((so - sp).mean() / sd),
                    "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "restricted_to_controls": ref is not None})
    return pd.DataFrame(out)


def main():
    D.mkdir(parents=True, exist_ok=True)
    df = paired()
    if len(df):
        df.round(4).to_csv(D / "paired_diff.csv", index=False)
    tw = twin_shift()
    if len(tw):
        tw.round(4).to_csv(D / "twin_shift.csv", index=False)
    txt = ("# Far CNN: biased vs matched no_bias control (paired over common bias subjects)\n\n```\n"
           + (df.round(3).to_string(index=False) if len(df) else "no complete biased/control pair yet (biased far CNN per-subject csv missing)")
           + "\n\nCNN far twin shift (SD units, bias subjects):\n" + (tw.round(3).to_string(index=False) if len(tw) else "none") + "\n```\n")
    (D / "summary.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
