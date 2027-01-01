"""Explanation audit on the far_bias location (19 Nov): localisation baselines for the far_bias diffusion models (seeds 0, 1) and the
matched no_bias controls scored on the same far_bias test images. Same functions as scripts/xai_baselines.py; only the run folder
(outputs/kaggle/*/xai-far) and the latents (data/latents_far/far_bias_test.pt) differ. Output: outputs/analysis/xai_cpu/far/."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import torch
import xai_baselines as B
import xai_metrics as X

OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "far"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ld = torch.load(ROOT / "data" / "latents_far" / "far_bias_test.pt", weights_only=False)
    lat_row = {str(n): i for i, n in enumerate(ld["filenames"])}
    dgrid = B.disease_grid()
    rows = []
    for b in X.load_bundles(False, pats=["xai-far"]):
        name = f"{b['family']}_{b['tag']}"
        df, _ = B.analyse_bundle(b, X._BR["brain"], X.BRAIN_ROW, ld["latents"], lat_row, dgrid)
        df.to_csv(OUT / f"{name}_per_subject.csv")
        rows += B.summarise(df, name)
        print(name, "done", len(df), flush=True)
    s = pd.DataFrame(rows)
    s.round(4).to_csv(OUT / "summary.csv", index=False)
    print(s[s["map"].str.startswith(("model", "ORACLE", "base:z_mag", "base:random", "base:local"))].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
