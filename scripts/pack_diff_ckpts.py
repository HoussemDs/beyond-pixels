"""Pack the EMA weights of every diffusion model with a stored final checkpoint into one dataset folder for the
level 1b readout refit (kaggle/diff_spatial_refit_kernel.py). Light: copies weights only. Output: data/diff_ckpts_1b/."""
import glob, hashlib, json, shutil, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from diff_refit import manifest_runs  # noqa: E402

OUT = ROOT / "data" / "diff_ckpts_1b"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
md = {}
for f in glob.glob(str(ROOT / "outputs/kaggle/*/*/**/*_ckpt_20000.pt"), recursive=True):
    md.setdefault(hashlib.md5(open(f, "rb").read()).hexdigest(), f)
runs, _ = manifest_runs()
want = [(k, run, float(g), json.loads((d / f"{k[0]}_test_summary.json").read_text())["ckpt_md5"]) for k, (d, run, g) in sorted(runs.items())]
extra = glob.glob(str(ROOT / "outputs/kaggle/account-a/train-near-r095-s1/outputs/diffusion_near_bias_seed1/checkpoints/near_bias_ckpt_20000.pt"))
want.append((("near_bias", "r0.95", 0, 1), "train-near-r095-s1", 0.2556, hashlib.md5(open(extra[0], "rb").read()).hexdigest()))
models = []
for (scen, sub, draw, seed), run, gap, h in want:
    if h not in md:
        print("no local checkpoint, skipped:", scen, sub, draw, seed, run)
        continue
    st = torch.load(md[h], map_location="cpu", weights_only=False)
    assert st.get("seed") in (None, seed), (run, st.get("seed"), seed)
    mid = f"{scen}_{sub}_d{draw}_seed{seed}"
    torch.save({"ema": st["ema"], "seed": st.get("seed"), "cell_id": st.get("cell_id")}, OUT / f"{mid}.pt")
    models.append({"id": mid, "scenario": scen, "subset": sub, "draw": draw, "seed": seed, "run": run, "gap": gap, "file": f"{mid}.pt", "source_ckpt_md5": h})
(OUT / "models.json").write_text(json.dumps({"models": models}, indent=1))
shutil.copy(ROOT / "kaggle" / "dfr_kernel.py", OUT / "dfr_kernel.py")
(OUT / "dataset-metadata.json").write_text(json.dumps({"title": "beyond-pixels-diff-ckpts-1b", "id": "account-b/beyond-pixels-diff-ckpts-1b", "licenses": [{"name": "CC0-1.0"}]}))
print(len(models), "models packed")
