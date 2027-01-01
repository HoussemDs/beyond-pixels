"""Far-location CNN explanation audit (CNN analogue of scripts/xai_far_audit.py). Per-subject mass in the exact far bias support E, mirrored
placebo mass, localisation AUROC (plus the other xai_baselines metrics) for the CNN IG and Grad-CAM maps. Reuses xai_baselines.analyse_bundle and
summarise unchanged; the far bias support is the saved bias_energy of each cnn_maps.npz (as for the near cell), the far test latents
(data/latents_far/far_bias_test.pt) feed the model-free baselines. Bundles: outputs/kaggle/*/xai-cnnfar-*/outputs/xai_cnn_far*_s*/ (biased
xai_cnn_far_s*, matched no_bias controls xai_cnn_farctrl_s*). Missing bundles are skipped. Output: outputs/analysis/xai_cpu/far_cnn/."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "analysis" / "xai_cpu" / "far_cnn"


def main():
    import torch
    import xai_baselines as B
    import xai_metrics as X
    OUT.mkdir(parents=True, exist_ok=True)
    ld = torch.load(ROOT / "data" / "latents_far" / "far_bias_test.pt", weights_only=False)
    lat_row = {str(n): i for i, n in enumerate(ld["filenames"])}
    dgrid = B.disease_grid()
    bundles = [b for b in X.load_bundles(False, pats=["xai-cnnfar-*"]) if b["tag"].startswith("cnn_far")]
    if not bundles:
        print("no far CNN bundles found"); return
    rows, dfs = [], {}
    ref = None  # subjects of the matched controls (pre-declared first 80): biased runs are also summarised on exactly these
    for b in bundles:
        if "farctrl" in b["tag"]:
            ref = set(b["names"]) if ref is None else ref & set(b["names"])
    rows_c = []
    for b in bundles:
        name = f"{b['family']}_{b['tag']}"
        miss = [n for n in b["names"] if n not in X.BRAIN_ROW or n not in lat_row]
        if miss:
            print("skip", name, "names missing from brain grid or latents:", len(miss)); continue
        df, _ = B.analyse_bundle(b, X._BR["brain"], X.BRAIN_ROW, ld["latents"], lat_row, dgrid)
        df.to_csv(OUT / f"{name}_per_subject.csv")
        rows += B.summarise(df, name)
        if ref is not None and len(df.index.intersection(list(ref))):
            rows_c += B.summarise(df.loc[df.index.isin(ref)], name)
        print(name, "done", len(df), flush=True)
    if not rows:
        return
    if rows_c:  # like-for-like table: every run on the control subjects only
        pd.DataFrame(rows_c).round(4).to_csv(OUT / "summary_common_subjects.csv", index=False)
    s = pd.DataFrame(rows)
    s.round(4).to_csv(OUT / "summary.csv", index=False)
    print(s[s["map"].str.startswith(("model", "ORACLE", "base:z_mag", "base:random", "base:local"))].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
