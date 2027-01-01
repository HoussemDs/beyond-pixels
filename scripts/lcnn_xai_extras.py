"""lcnn explanation audit, secondary checks per cell (19 Nov): causal patching recovery, cascading randomisation, blind detection, IG completeness,
next to the diffusion values of the same cells. Reads small per-run tables only (kernel outputs outputs/kaggle/*/lcnn-xai-*/outputs/lcnn_xai/<tag>/ and
outputs/analysis/xai/diffusion_*_per_subject.csv, outputs/analysis/xai_cpu/far/patch_sanity.csv). Seconds. Output outputs/analysis/lcnn_xai/extras.md and extras_runs.csv.
Patching recovery (xai_metrics.recovery): share of the own-to-twin margin change recovered when the top-k voxels are replaced, area over log2 k, k = 2..128 voxels
(the bias support is about 11 voxels). Diffusion patching uses 32 of 64 noise pairs, so no family claim is made from it (as in the paper)."""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis" / "lcnn_xai"
rows = []
for d in sorted(glob.glob(str(ROOT / "outputs/kaggle/*/lcnn-xai-*/outputs/lcnn_xai/*/"))):
    d = Path(d)
    if "smoke" in str(d) or not (d / "per_subject.csv").exists():
        continue
    p = json.load(open(d / "provenance.json"))
    ps = pd.read_csv(d / "per_subject.csv")
    san = pd.read_csv(d / "sanity.csv")
    blind = json.load(open(d / "blind.json"))
    r = {"tag": p["tag"], "cell": p["location"], "role": p["role"], "seed": p["seed"], "ig_steps": p["ig_steps"], "median_rel_resid": p["median_rel_resid"], "max_rel_resid": p["max_rel_resid"]}
    for c in ("ig:morf_signed", "ig:lerf_signed", "ig:morf_abs", "gradcam:morf_signed", "gradcam:lerf_signed", "random"):
        col = f"patch|{c}|recovery"
        r[f"patch {c}"] = float(ps[col].mean())
    for m in ("ig", "gradcam"):
        s = san[san.method == m].set_index("randomised_upto")["median_abs_spearman"]
        r[f"rand {m} fc only"], r[f"rand {m} to conv1"] = float(s["fc"]), float(s["conv1+bn1"])
        r[f"blind {m} overlap"], r[f"blind {m} p"] = blind[m]["top12_overlap_with_E"], blind[m]["p_perm"]
    rows.append(r)
df = pd.DataFrame(rows)
df.round(4).to_csv(OUT / "extras_runs.csv", index=False)
# diffusion references
ref = []
for cell, files in {"near_full": [f"diffusion_diff_full_s{s}" for s in (0, 1)], "near_r095": [f"diffusion_diff_r095_d0_s{s}" for s in (0, 1)]}.items():
    for f in files:
        q = pd.read_csv(ROOT / "outputs/analysis/xai" / f"{f}_per_subject.csv")
        ref.append({"cell": cell, "run": f, **{c: float(q[f"patch|{c}|recovery"].mean()) for c in ("native:morf_signed", "native:lerf_signed", "random")}})
ps_ = pd.read_csv(ROOT / "outputs/analysis/xai_cpu/far/patch_sanity.csv")
for _, q in ps_.iterrows():
    ref.append({"cell": q["group"], "run": q["run"], "native:morf_signed": q["native:morf_signed"], "native:lerf_signed": q["native:lerf_signed"], "random": q["random"], "rand_native": q["random_median_abs_spearman"]})
ref = pd.DataFrame(ref)
ref.round(4).to_csv(OUT / "extras_diffusion_reference.csv", index=False)
txt = ["# lcnn secondary audit checks (mean [min, max] over 4 seeds) and diffusion reference", "", "```"]
for (cell, role), g in df.groupby(["cell", "role"]):
    txt.append(f"{cell} {role} (k={len(g)})")
    for c in df.columns:
        if c in ("tag", "cell", "role", "seed"):
            continue
        txt.append(f"   {c:34s} {g[c].mean():.3f} [{g[c].min():.3f}, {g[c].max():.3f}]")
txt += ["```", "", "Diffusion reference (patching recovery, native map; control rows are checkpoints without the bias):", "```", ref.round(3).to_string(index=False), "```"]
(OUT / "extras.md").write_text("\n".join(txt))
print("\n".join(txt))
