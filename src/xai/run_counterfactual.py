"""RQ4 runner (plan v10, amendment R4). One checkpoint, the declared grid (t0 x cfg, generators A and B), 100 bias subjects drawn with a fixed seed (0) from the test
bias subjects BEFORE any result existed, metrics from src/xai/counterfactual.py and src/metrics/counterfactual.py. Inputs: --inputs data/xai_cf/cf_inputs.npz
(scripts/prep_cf_inputs.py: train and val only). Output <out>/cf_rows.csv (one row per subject, generator, t0, cfg) and cf_summary.json. Never judged on conflicting or
counterfactual data; the headline cell t0 0.5, w 3 is declared in docs/analysis-plan.md. --smoke: 3 subjects, headline cell, 4 DDIM steps (CPU test)."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.eval_real import load_set  # noqa: E402
from src.metrics.counterfactual import tea  # noqa: E402
from src.models.latent_unet import LatentUNet3D  # noqa: E402
import src.xai.counterfactual as CF  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--latents", required=True)
    p.add_argument("--paired-latents", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-subjects", type=int, default=100)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--subject-seed", type=int, default=0)
    p.add_argument("--eps-seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in sorted(vars(a).items()) if k not in ("out",)}
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
    print(f"config hash {h}; torch {torch.__version__}, numpy {np.__version__}, device {device.type}", flush=True)
    state = torch.load(a.ckpt, map_location=device, weights_only=False)
    model = LatentUNet3D(in_ch=3, base=32, num_classes=2).to(device)
    model.load_state_dict(state["ema"]); model.eval()
    own, pair = load_set(a.latents), load_set(a.paired_latents)
    assert pair["names"] == own["names"]
    z = np.load(a.inputs)
    d_D, d_B = torch.tensor(z["d_D"]), torch.tensor(z["d_B"])
    probe = {"mu": z["probe_mu"], "sd": z["probe_sd"], "w": z["probe_w"], "b": z["probe_b"]}
    D_mask = z["D_mask"].astype(bool)
    bias_idx = np.where(own["bias"] == 1)[0]
    n = 3 if a.smoke else a.n_subjects
    rng = np.random.default_rng(a.subject_seed)
    idx = np.sort(rng.choice(bias_idx, size=min(n, len(bias_idx)), replace=False))
    grid = [(CF.HEADLINE[0], CF.HEADLINE[1])] if a.smoke else [(t0, w) for t0 in CF.GRID_T0 for w in CF.GRID_W]
    steps = 4 if a.smoke else a.steps
    x_all = own["latents"].float()
    rows = []
    for b0 in range(0, len(idx), a.batch):
        bi = idx[b0:b0 + a.batch]
        x0 = x_all[bi].to(device)
        xp = pair["latents"].float()[bi]
        y = own["labels"][bi]
        tgt = 1 - y
        E = ((own["latents"].float()[bi] - xp) ** 2).sum(1).numpy()  # (b, D, H, W)
        g = torch.Generator().manual_seed(a.eps_seed + int(bi[0]))
        eps = torch.randn(x0.shape, generator=g).to(device)
        for (t0, w) in grid:
            for gen in ("A", "B"):
                outs = torch.empty_like(x0)
                for tc in (0, 1):
                    sel = np.where(tgt == tc)[0]
                    if len(sel) == 0:
                        continue
                    xs = x0[sel]
                    if gen == "A":
                        outs[sel] = CF.generator_A(model, xs, tc, t0, w, eps[sel])
                    else:
                        # original class per subject is 1 - tc for every member of this group
                        outs[sel] = CF.generator_B(model, xs, 1 - tc, tc, t0, w, steps=steps)
                delta = (outs - x0).cpu()
                sign = torch.tensor(np.where(tgt == 1, 1.0, -1.0), dtype=torch.float32)
                effD = (CF.project_coeff(delta, d_D) * sign).numpy()
                bch = CF.project_coeff(delta, d_B).numpy()
                marg = CF.probe_margin(probe, outs.cpu().reshape(len(bi), -1).numpy())
                marg0 = CF.probe_margin(probe, x0.cpu().reshape(len(bi), -1).numpy())
                for k in range(len(bi)):
                    dm = delta[k].norm(dim=0).numpy()
                    mB = E[k] >= 0.25 * E[k].max()
                    t_ = tea(dm, np.zeros_like(dm), D_mask, mB, lambda c: 0.0)
                    rows.append({"subject": own["names"][bi[k]], "label": int(y[k]), "aligned": int(y[k] == 1), "gen": gen, "t0": t0, "cfg": w,
                                 "eff_D": float(effD[k]), "bias_change": float(bch[k]), "tea_effectiveness": t_["effectiveness"], "tea_amplification": t_["amplification"],
                                 "edit_in_D": t_["error_in_D"], "edit_in_B": t_["error_in_B"], "edit_norm_ratio": float(delta[k].norm() / d_D.norm()),
                                 "valid": float((marg[k] > 0) == (tgt[k] == 1)), "valid_orig": float((marg0[k] > 0) == (y[k] == 1))})
        print(f"subjects {b0 + len(bi)}/{len(idx)} done in {time.time() - t_start:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "cf_rows.csv", index=False)
    summ = df.groupby(["gen", "t0", "cfg"])[["eff_D", "bias_change", "tea_effectiveness", "tea_amplification", "edit_norm_ratio", "valid"]].mean().reset_index()
    (out / "cf_summary.json").write_text(json.dumps({"config_hash": h, "ckpt": a.ckpt, "n_subjects": len(idx), "steps": steps, "summary": summ.round(4).to_dict("records"),
                                                      "minutes": round((time.time() - t_start) / 60, 1)}, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
