"""Bootstrap over RUNS for the twin shift (PAPER tab:twinruns): per family, scenario and subset, the mean over runs with the range and a 95% percentile
interval from resampling the runs (5000 draws, rng seed 0). With 2 to 5 runs the interval is coarse and comes mostly from the range; it is a
statement of how little the runs pin down, not a test. Local CPU, seconds, saved twin_invariance output only.
Usage: .venv/bin/python scripts/twin_run_bootstrap.py   Output: outputs/analysis/xai_cpu/twin/run_bootstrap.md"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
d = pd.read_csv("outputs/analysis/xai_cpu/twin/per_run.csv")
d = d[((d.family == "cnn") & (d.variant == "v2")) | ((d.family == "diffusion") & (d.variant == "v1"))]  # plain protocol runs only (no regularisation arms, no aug-light)
rng = np.random.default_rng(0)
L = ["# Twin shift (SD): mean over runs, range, and 95% interval from resampling runs", "",
     "| family | scenario | subset | runs | mean | min | max | 95% interval (runs) |", "|---|---|---|---|---|---|---|---|"]
for (fam, sc, sub), g in d.groupby(["family", "scenario", "subset"]):
    v = g.shift_z_mean.values
    bs = [rng.choice(v, len(v)).mean() for _ in range(5000)]
    L.append(f"| {fam} | {sc} | {sub} | {len(v)} | {v.mean():.2f} | {v.min():.2f} | {v.max():.2f} | [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] |")
Path("outputs/analysis/xai_cpu/twin/run_bootstrap.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
