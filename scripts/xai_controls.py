"""Negative-control comparison (plan v10, R10, T1 follow-up): maps of the biased models vs the matched no_bias control models, scored on the SAME near_bias
test subjects (control maps come from G1 for diffusion and G2 for the CNN). CPU, seconds. Reads outputs/analysis/xai_cpu/baselines/<run>_per_subject.csv
(written by scripts/xai_baselines.py after the G1 and G2 outputs are downloaded to outputs/kaggle/<acct>/xai-g1|xai-g2).
Because the control model has no bias, its causal reliance R is about 0: the comparison uses brain-mass-normalised mass in the exact bias support E, the
mass ratio to the mirrored placebo, and localisation AUROC, as paired differences (biased minus control) over the common bias subjects with a subject
bootstrap 95 percent interval (2000 draws). A control that still lights up the bias location (mass in E well above the placebo) is a FINDING.
Also adds the control twin shift (unit free, from the saved score_own and score_paired of the control map files) for the diffusion pairs.
Pairs (biased, control), declared before the run: diffusion full s0/s1 vs ctrl_full_s0/s1, r0.95 d0 s0/s1 vs ctrl_n740_d0_s0/s1, r0.95 d1 and d2 vs ctrl_n740_d1_s0 and d2;
CNN full s0 vs cnn_ctrl_full_s0, r0.95 d0 s0 vs cnn_ctrl_n740_s0. Output outputs/analysis/xai_cpu/controls/{paired_diff.csv,summary.md}. Tests: tests/test_xai_controls.py."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "outputs" / "analysis" / "xai_cpu" / "baselines"
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "controls"
PAIRS = [("diffusion_diff_full_s0", "diffusion_ctrl_full_s0", "model:native"), ("diffusion_diff_full_s1", "diffusion_ctrl_full_s1", "model:native"),
         ("diffusion_diff_r095_d0_s0", "diffusion_ctrl_n740_d0_s0", "model:native"), ("diffusion_diff_r095_d0_s1", "diffusion_ctrl_n740_d0_s1", "model:native"),
         ("diffusion_diff_r095_d1_s0", "diffusion_ctrl_n740_d1_s0", "model:native"), ("diffusion_diff_r095_d2_s0", "diffusion_ctrl_n740_d2_s0", "model:native"),
         ("cnn_cnn_full_s0", "cnn_cnn_ctrl_full_s0", "model:ig"), ("cnn_cnn_r095_d0_s0", "cnn_cnn_ctrl_n740_s0", "model:ig"),
         ("cnn_cnn_full_s0", "cnn_cnn_ctrl_full_s0", "model:gradcam"), ("cnn_cnn_r095_d0_s0", "cnn_cnn_ctrl_n740_s0", "model:gradcam")]
METRICS = ("mass", "auroc", "mass_mirror")


def boot_mean_diff(a, b, B=2000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)


def paired_rows(df_b, df_c, m, label_b, label_c):
    common = df_b.index.intersection(df_c.index)
    rows = []
    r = {"biased": label_b, "control": label_c, "map": m, "n_common": len(common)}
    for k in METRICS:
        col = f"{m}|{k}"
        est, lo, hi, n = boot_mean_diff(df_b.loc[common, col], df_c.loc[common, col])
        r[f"{k}_biased"] = float(df_b.loc[common, col].mean()); r[f"{k}_control"] = float(df_c.loc[common, col].mean())
        r[f"{k}_diff"], r[f"{k}_lo"], r[f"{k}_hi"] = est, lo, hi
    mb = df_b.loc[common, f"{m}|mass"] / df_b.loc[common, f"{m}|mass_mirror"].replace(0, np.nan)
    mc = df_c.loc[common, f"{m}|mass"] / df_c.loc[common, f"{m}|mass_mirror"].replace(0, np.nan)
    r["mass_over_mirror_biased"], r["mass_over_mirror_control"] = float(np.nanmedian(mb)), float(np.nanmedian(mc))
    rows.append(r)
    return rows


def control_twin_shift():
    """Unit-free twin shift of the matched control models from the G1 map files (score_own - score_paired over bias subjects / SD of paired scores)."""
    out = []
    for f in sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai-g1" / "outputs" / "xai_*" / "diffusion_maps.npz"))):
        d = np.load(f, allow_pickle=True)
        bi = d["bias"] == 1
        so, sp = d["score_own"][bi].astype(float), d["score_paired"][bi].astype(float)
        out.append({"run": Path(f).parent.name.replace("xai_", ""), "n_bias": int(bi.sum()), "twin_shift_z": float((so - sp).mean() / sp.std())})
    return pd.DataFrame(out)


def cnn_twin_shift():
    """CNN twin shift in one unit, bias subjects only. Biased runs are restricted to the subjects of the control runs (the pre-declared first 80), so the comparison is like for like."""
    files = sorted(glob.glob(str(ROOT / "outputs" / "kaggle" / "*" / "xai*" / "outputs" / "xai_cnn_*" / "cnn_maps.npz")))
    ctrl = [f for f in files if "xai_cnn_ctrl_" in f]
    ref = set(str(n) for n in np.load(ctrl[0], allow_pickle=True)["names"]) if ctrl else None
    out = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        keep = np.array([(str(n) in ref) if ref else True for n in d["names"]]) & (d["bias"] == 1)
        so, sp = d["fx_own"][keep].astype(float), d["fx_paired"][keep].astype(float)
        out.append({"run": Path(f).parent.name.replace("xai_", ""), "n": int(keep.sum()), "twin_shift_z": float((so - sp).mean() / sp.std())})
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for b, c, m in PAIRS:
        fb, fc = B / f"{b}_per_subject.csv", B / f"{c}_per_subject.csv"
        if not (fb.exists() and fc.exists()):
            print("missing", b, c); continue
        rows += paired_rows(pd.read_csv(fb, index_col=0), pd.read_csv(fc, index_col=0), m, b, c)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "paired_diff.csv", index=False)
    tw = control_twin_shift()
    txt = "# Biased vs matched no_bias control maps (paired over common bias subjects)\n\n```\n" + (df.round(3).to_string(index=False) if len(df) else "no control maps yet") \
          + "\n\nControl twin shift (diffusion, G1):\n" + (tw.round(3).to_string(index=False) if len(tw) else "none") + "\n\nCNN twin shift (biased and control, G2):\n" + cnn_twin_shift().round(3).to_string(index=False) + "\n```\n"
    (OUT / "summary.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
