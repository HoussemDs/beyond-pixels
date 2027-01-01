"""Pack the CNN checkpoints for the DFR kernel (kaggle/dfr_kernel.py): base-arm bestmatched_fp16.pt files of the raw-volume
CNN runs under outputs/kaggle/*/, copied to data/dfr_ckpts/ with a models.json. Usage:
  .venv/bin/python scripts/pack_dfr_ckpts.py [--out data/dfr_ckpts] ; then kaggle datasets create/version -p <out> --dir-mode zip
Only base arm (tags v2_full, v2_r080_dN, v2_r095_dN) of near_bias and far_bias; controls and regularised arms are left out
(DROPOUT arms need a different head; no-bias controls are not debiased)."""
import argparse, json, re, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "data" / "dfr_ckpts")); ap.add_argument("--only", default="", help="comma list of substrings of the model id (e.g. far_bias/full/d0/seed4)"); a = ap.parse_args()
out = Path(a.out); shutil.rmtree(out, ignore_errors=True); (out / "ckpts").mkdir(parents=True)
pat = re.compile(r"cnn_(near_bias|far_bias)_v2_(full|r080_d(\d)|r095_d(\d))$")
models = []
for p in sorted((ROOT / "outputs" / "kaggle").glob("*/*/outputs/cnn_*_v2_*/seed*/bestmatched_fp16.pt")):
    m = pat.match(p.parents[1].name)
    if not m:
        continue
    scen, sub = m.group(1), m.group(2)
    draw = int(m.group(3) or m.group(4) or 0)
    subset = "full" if sub == "full" else ("r0.80" if sub.startswith("r080") else "r0.95")
    seed = int(p.parent.name[4:])
    mid = f"{scen}/{subset}/d{draw}/seed{seed}"
    if a.only and not any(x in mid for x in a.only.split(",")):
        continue
    if any(x["id"] == mid for x in models):
        raise SystemExit(f"duplicate checkpoint for {mid}: {p}")
    dst = out / "ckpts" / (mid.replace("/", "_") + ".pt")
    shutil.copy(p, dst)
    models.append({"id": mid, "scenario": scen, "subset": subset, "draw": draw, "seed": seed, "arm": "base",
                   "file": f"ckpts/{dst.name}", "source": str(p.relative_to(ROOT / "outputs" / "kaggle"))})
(out / "models.json").write_text(json.dumps({"models": models}, indent=1))
print(len(models), "checkpoints,", sum(f.stat().st_size for f in (out / "ckpts").iterdir()) / 1e6, "MB")
for m in models: print(m["id"])
