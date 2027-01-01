"""Kaggle CPU kernel: per-subject explanation tables from saved diffusion map bundles (no local compute).
For every diffusion_maps.npz under /kaggle/input: baselines table (xai_baselines.analyse_bundle) and the association table of
scripts/xai_far_confound.py (xai_metrics.per_subject_table plus bias amplitude E, E_in, E_out, anatomy S and disease D).
Tags starting with 'far' use the far_bias test latents, all others the near_bias test latents. Metric code is imported unchanged
from the lcnn-xai-code dataset. Output: /kaggle/working/xai_tables/<tag>_{baselines,assoc}.csv, summary.csv."""
import glob
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

repo = Path("/tmp/repo")


def one(pattern):
    hits = sorted({os.path.realpath(h) for h in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)})
    pref = [h for h in hits if "lcnn-xai-code" in h]  # verified copies of the metric code (md5 in data/stage_lcnn_xai/MD5.txt)
    hits = pref or hits
    assert len(hits) == 1, (pattern, hits)
    return Path(hits[0])


for src, dst in (("xai_metrics.py", "scripts"), ("xai_baselines.py", "scripts"), ("xai_report_v10.py", "scripts"),
                 ("brain_grid_test.npz", "data/masks"), ("disease_grid.npy", "data/masks")):
    (repo / dst).mkdir(parents=True, exist_ok=True)
    shutil.copy(one(src), repo / dst / src)
sys.path.insert(0, str(repo / "scripts"))
import torch  # noqa: E402
import xai_baselines as B  # noqa: E402
import xai_metrics as X  # noqa: E402
import xai_report_v10 as R10  # noqa: E402

LAT = {s: torch.load(one(f"{s}_bias_test.pt"), map_location="cpu", weights_only=False) for s in ("near", "far")
       if glob.glob(f"/kaggle/input/**/{s}_bias_test.pt", recursive=True)}
out = Path("/kaggle/working/xai_tables")
out.mkdir(parents=True, exist_ok=True)
dgrid = B.disease_grid()
rows, seen, failed = [], set(), []
for f in sorted(glob.glob("/kaggle/input/**/diffusion_maps.npz", recursive=True)):
    f = Path(f)
    tag = f.parent.name.replace("xai_", "")
    if tag in seen:
        continue
    seen.add(tag)
    try:
        d = np.load(f, allow_pickle=True)
        d = X.Z({k: d[k] for k in d.files})
        sanity = dict(np.load(f.parent / "sanity.npz", allow_pickle=True)) if (f.parent / "sanity.npz").exists() else None
        b = X.bundle_diffusion(d, None, sanity, tag)
        ld = LAT["far" if tag.startswith("far") else "near"]
        row = {str(n): i for i, n in enumerate(ld["filenames"])}
        df, _ = B.analyse_bundle(b, X._BR["brain"], X.BRAIN_ROW, ld["latents"], row, dgrid)
        df.to_csv(out / f"{tag}_baselines.csv")
        rows += B.summarise(df, tag)
        t = X.per_subject_table(b).reset_index()
        E = b["E"].reshape(len(b["names"]), -1).astype(float)
        tot = E.sum(1)
        ein = np.where(E >= 0.25 * E.max(1, keepdims=True), E, 0.0).sum(1)
        mp = dict(zip(b["names"], zip(tot, ein, tot - ein)))
        for i, c in enumerate(("E", "Ein", "Eout")):
            t[c] = t["name"].map(lambda n: mp[n][i])
        sd = np.array([R10.parse_name(n) for n in t["name"]])
        t["S"], t["D"] = sd[:, 0], sd[:, 1]
        t.to_csv(out / f"{tag}_assoc.csv", index=False)
        print(tag, "done", len(df), flush=True)
    except Exception as e:
        failed.append((tag, repr(e)))
        print(tag, "FAILED", repr(e), flush=True)
pd.DataFrame(rows).round(4).to_csv(out / "summary.csv", index=False)
print("bundles", len(seen), "failed", failed)
assert not failed and seen
