"""Pack the regularised-arm CNN checkpoints (r0.95 draw 0: dropout, augdrop, augstab, dropstab, stabbn) for the DFR kernel
(kaggle/dfr_kernel.py). The old 'stab' arm (before the BatchNorm fix) is excluded. Output data/dfr_ckpts_arms + models.json.
  .venv/bin/python scripts/pack_dfr_arm_ckpts.py ; then kaggle datasets create -p data/dfr_ckpts_arms --dir-mode zip"""
import json, re, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SET2 = "--set2" in sys.argv  # 3 Dec: the two arms not refitted on 22 Nov (augmentation alone, all three with the BN fix)
NAME = "arms2" if SET2 else "arms"
out = ROOT / "data" / f"dfr_ckpts_{NAME}"; shutil.rmtree(out, ignore_errors=True); (out / "ckpts").mkdir(parents=True)
pat = re.compile(r"cnn_near_bias_v2(%s)_r095_d0$" % ("aug|allbn" if SET2 else "dropout|augdrop|augstab|dropstab|stabbn"))
models, seen = [], set()
for p in sorted((ROOT / "outputs" / "kaggle").glob("*/*/outputs/cnn_near_bias_v2*_r095_d0/seed*/bestmatched_fp16.pt")):
    m = pat.match(p.parents[1].name)
    if not m: continue
    arm, seed = m.group(1), int(p.parent.name[4:])
    mid = f"near_bias/r0.95/d0/{arm}/seed{seed}"
    if mid in seen: raise SystemExit(f"duplicate {mid}: {p}")
    seen.add(mid)
    dst = out / "ckpts" / (mid.replace("/", "_") + ".pt"); shutil.copy(p, dst)
    models.append({"id": mid, "scenario": "near_bias", "subset": "r0.95", "draw": 0, "seed": seed, "arm": arm,
                   "file": f"ckpts/{dst.name}", "source": str(p.relative_to(ROOT / "outputs" / "kaggle"))})
if SET2:  # the matched no-bias controls of the base CNN were never refitted: add them (3 Dec)
    for sub, folder, n in (("full", "cnn_no_bias_v2_full", 6), ("n740", "cnn_no_bias_v2_n740_d0", 4)):
        for p in sorted((ROOT / "outputs" / "kaggle").glob(f"*/*/outputs/{folder}/seed*/bestmatched_fp16.pt")):
            seed = int(p.parent.name[4:])
            mid = f"no_bias/{sub}/d0/base/seed{seed}"
            if mid in seen: raise SystemExit(f"duplicate {mid}: {p}")
            seen.add(mid)
            dst = out / "ckpts" / (mid.replace("/", "_") + ".pt"); shutil.copy(p, dst)
            models.append({"id": mid, "scenario": "no_bias", "subset": sub, "draw": 0, "seed": seed, "arm": "base",
                           "file": f"ckpts/{dst.name}", "source": str(p.relative_to(ROOT / "outputs" / "kaggle"))})
    for p in sorted((ROOT / "outputs" / "kaggle").glob("*/*/outputs/cnn_near_bias_v2_r080_d2/seed*/bestmatched_fp16.pt")):  # not in the 26 of 22 Nov
        seed = int(p.parent.name[4:])
        mid = f"near_bias/r0.80/d2/base/seed{seed}"
        dst = out / "ckpts" / (mid.replace("/", "_") + ".pt"); shutil.copy(p, dst)
        models.append({"id": mid, "scenario": "near_bias", "subset": "r0.80", "draw": 2, "seed": seed, "arm": "base",
                       "file": f"ckpts/{dst.name}", "source": str(p.relative_to(ROOT / "outputs" / "kaggle"))})
(out / "models.json").write_text(json.dumps({"models": models}, indent=1))
(out / "dataset-metadata.json").write_text(json.dumps({"title": f"beyond-pixels-cnn-ckpts-{NAME}", "id": f"account-b/beyond-pixels-cnn-ckpts-{NAME}", "licenses": [{"name": "CC0-1.0"}]}))
from collections import Counter
print(len(models), dict(Counter(x["arm"] for x in models)), sum(f.stat().st_size for f in (out / "ckpts").iterdir()) / 1e6, "MB")
