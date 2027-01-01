"""Negative control for the explanation-reliance association (review item B6, 17 Nov): the same partial Spearman analysis as scripts/xai_report_v10.py applied to the
matched no_bias diffusion control maps (G1) scored on the biased test images, so the association of the biased models can be read against a model that was never trained
with the bias. Metric: signed attribution mass in the bias support (threshold 0.25), reliance R = score(own) - score(twin) of the control model, covariates as in the
report (E; E, label, anatomy S, disease effect D) and within label groups. Subject bootstrap 95 percent interval (1000 draws). CPU, a few minutes.
Output outputs/analysis/xai_cpu/report_v10/control_partial.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import xai_metrics as X  # noqa: E402
import xai_report_v10 as R10  # noqa: E402
from xai_report import boot_partial  # noqa: E402

OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "report_v10"


def main(boot=1000):
    rng = np.random.default_rng(3)
    rows = []
    bundles = X.load_bundles(False, controls=True)
    ref = next((set(b["names"]) for b in bundles if b["tag"].startswith("cnn_ctrl_")), None)
    for b in bundles:
        is_cnn_biased = b["family"] == "cnn" and not b["tag"].startswith("cnn_ctrl_")
        if not (b["family"] == "diffusion" and b["tag"].startswith("ctrl_")) and not (b["family"] == "cnn"):
            continue  # diffusion G1 controls, CNN G2 controls and (like for like) biased CNNs restricted to the control subjects (17 Nov)
        df = X.per_subject_table(b).reset_index()
        if is_cnn_biased and ref is not None:
            df = df[df["name"].isin(ref)].reset_index(drop=True)
        df["E"] = df["name"].map(dict(zip(b["names"], b["E"].reshape(len(b["names"]), -1).sum(1))))
        sd = np.array([R10.parse_name(n) for n in df["name"]]); df["S"], df["D"] = sd[:, 0], sd[:, 1]
        col = "native|signedmass_0.25" if b["family"] == "diffusion" else "ig|signedmass_0.25"
        for cov, cols, grp in (("E", ["E"], None), ("E+label+S+D", ["E", "label", "S", "D"], None), ("E | conflicting", ["E"], 0), ("E | aligned", ["E"], 1)):
            sub = df if grp is None else df[df["label"] == grp]
            x, y = sub[col].to_numpy(float), sub["R"].to_numpy(float)
            Z = sub[cols].to_numpy(float)
            est = R10.partial_multi(x, y, Z)
            bs = [R10.partial_multi(x[i], y[i], Z[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(boot))]
            rows.append({"run": b["tag"], "family": b["family"], "covariates": cov, "n": len(sub), "partial_rho": est, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                         "R_sd": float(np.std(y))})
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(OUT / "control_partial.csv", index=False)
    print(d.pivot_table(index="run", columns="covariates", values="partial_rho").round(2).to_string())


if __name__ == "__main__":
    main()
