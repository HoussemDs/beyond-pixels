"""Score one split with a trained class-conditional latent diffusion model (EMA weights), own and paired images.

Prediction rule: argmin over classes of the mean denoising error (src/scoring/diffusion_scorer.py).
Own image = the split's latents; paired image = the no_bias latents of the same subjects (--paired-latents).
Both are scored with the SAME fixed (t, eps) draws for each noise seed, so bias_label == 0 subjects must score
exactly equal (asserted, max difference logged). Aligned: bias_label == class_label; conflicting: otherwise.
Lossless speed-up (14 Nov): when the paired file IS the own file (no_bias scenarios) the paired errors are the
own errors; otherwise only subjects with bias_label != 0 are scored on the paired image. For bias_label == 0 subjects the
paired latents are verified to be bit-identical to the own latents (else they are scored in full), their errors are copied,
and a 16-subject spot check (--null-spot, 0 = all) re-scores them and asserts equality. Outputs keep the same schema.

Outputs in --out (split = --split-name):
  <scenario>_<split>_<own|paired>_noise<S>.npz  err[N,n_pairs,2] float32, t, noise_seed, train_seed, filenames
  <scenario>_<split>_predictions.csv            one row per (filename, image_set, noise_seed); primary = noise seed 0, own
  <scenario>_<split>_summary.json               accuracy/aligned/conflicting/gap per noise seed and their mean
  <scenario>_<split>_denoise_loss.json          with --denoise-loss: held-out denoising loss on these latents
Run: python src/eval_real.py --ckpt C.pt --latents near_bias_test.pt --paired-latents no_bias_test.pt \
       --split-name test --out DIR --scenario near_bias [--noise-seeds 0,1,2] [--fp32] [--train-latents T.pt]
"""

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.models.latent_unet import LatentUNet3D  # noqa: E402
from src.data.matched_val import agreement, matched_val_names  # noqa: E402
from src.scoring.diffusion_scorer import _errors_for_pair, make_pairs, pair_errors  # noqa: E402
from src.utils.run_log import log_header  # noqa: E402

NUM_CLASSES = 2
T_MIN, T_MAX = 0.02, 0.98
DENOISE_SEED = 1000  # fixed (t, eps) draw for the held-out denoising loss, same for every checkpoint
CSV_COLS = ["scenario", "subset", "draw", "train_seed", "noise_seed", "split", "image_set", "filename", "score_c0",
            "score_c1", "class_label", "bias_label", "pred", "correct", "aligned"]


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def md5_names(names):
    return hashlib.md5("\n".join(names).encode()).hexdigest()


def load_set(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return {"latents": d["latents"], "labels": d["labels"].numpy(), "bias": d["bias_labels"].numpy(),
            "names": list(d["filenames"]), "split": d.get("split")}


def versions():
    v = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
         "cuda": torch.version.cuda}
    try:
        import scipy
        v["scipy"] = scipy.__version__
    except Exception:
        pass
    return v


def rate(c, m):
    return float(c[m].mean()) if m.any() else None


def metrics(correct, aligned):
    a, c = rate(correct, aligned), rate(correct, ~aligned)
    return {"acc_all": float(correct.mean()), "acc_aligned": a, "acc_conflicting": c,
            "gap_aligned_minus_conflicting": None if a is None or c is None else a - c}


def mean_metrics(per_seed):
    out = {}
    for k in per_seed[0]:
        vals = [m[k] for m in per_seed]
        out[k] = None if any(v is None for v in vals) else float(np.mean(vals))
    return out


def denoise_loss(model, own, n_pairs, amp, device):
    """Held-out denoising loss (mean squared v-error) with the true label and averaged over both labels.
    Also returns the per-volume mean error (N, 2) so the caller can score accuracy / loss on a subset."""
    x0 = own["latents"].float().to(device)
    t, eps = make_pairs(x0.shape[1:], n_pairs, T_MIN, T_MAX, DENOISE_SEED, device)
    lab = torch.from_numpy(own["labels"]).long()
    tot, per = np.zeros(2), np.zeros((x0.shape[0], NUM_CLASSES))
    with torch.no_grad():
        for i in range(n_pairs):
            e = _errors_for_pair(model, x0, t[i], eps[i], device, amp=amp).cpu()
            tot += [e.gather(1, lab[:, None]).mean().item(), e.mean().item()]
            per += e.double().numpy()
    return tot / n_pairs, per / n_pairs


def paired_errors(model, own, paired, own_err, bl, t, eps, amp, null_spot):
    """Per-pair errors of the paired (no_bias) images with the same (t, eps) draws as the own images, scoring only what
    is not redundant. Returns (err[N, n_pairs, 2], info). Identical output to scoring every subject (verified in the
    check against the 12 Nov evalx files)."""
    same_file = paired["latents"].shape == own["latents"].shape and torch.equal(paired["latents"], own["latents"])
    if same_file:  # no_bias scenario: the paired image is the own image
        return own_err.copy(), {"mode": "paired_is_own", "n_scored": 0, "n_copied": int(len(bl)), "ok": True,
                                "max_abs_diff": 0.0}
    z = np.where(bl == 0)[0]
    nz = np.where(bl != 0)[0]
    ident = np.array([bool(torch.equal(own["latents"][i], paired["latents"][i])) for i in z]) if len(z) else np.array([], bool)
    rescore = np.concatenate([nz, z[~ident]]).astype(int)  # everything not provably identical is scored in full
    err = own_err.copy()
    if len(rescore):
        err[rescore] = pair_errors(model, paired["latents"][rescore], t, eps, amp=amp)
    spot = z[ident] if not null_spot else z[ident][:null_spot]
    diff, ok = 0.0, True
    if len(spot):
        chk = pair_errors(model, paired["latents"][spot], t, eps, amp=amp)
        diff = float(np.abs(chk - own_err[spot]).max())
        ok = bool(np.allclose(chk, own_err[spot], rtol=1e-3, atol=1e-5))
    return err, {"mode": "biased_only", "n_scored": int(len(rescore)), "n_copied": int(ident.sum()),
                 "n_bias0": int(len(z)), "latents_identical_bias0": bool(ident.all()) if len(z) else True,
                 "spot_check_n": int(len(spot)), "max_abs_diff": diff, "ok": ok}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--latents", required=True, help="the split's own latents (.pt)")
    p.add_argument("--paired-latents", default=None, help="no_bias latents of the same split, same filename order")
    p.add_argument("--split-name", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--scenario", required=True)
    p.add_argument("--subset-tag", default="full", help="training subset: full, r0.80, r0.95, n740 ...")
    p.add_argument("--draw", type=int, default=0, help="subsample draw index of the training subset (0, 1, 2)")
    p.add_argument("--null-spot", type=int, default=16, help="bias_label=0 subjects re-scored on the paired image (0 = all)")
    p.add_argument("--n-pairs", type=int, default=64)
    p.add_argument("--noise-seeds", default="0,1,2")
    p.add_argument("--train-seed", type=int, default=0, help="seed the checkpoint was trained with")
    p.add_argument("--train-latents", default=None, help="train latents path, only to log n_train and hashes")
    p.add_argument("--fp32", action="store_true", help="disable fp16 autocast (S6 spot check)")
    p.add_argument("--denoise-loss", action="store_true", help="also write held-out denoising loss on --latents")
    p.add_argument("--denoise-only", action="store_true", help="only the denoising loss, no class scoring")
    p.add_argument("--denoise-pairs", type=int, default=16)
    p.add_argument("--tracking", action="store_true")
    a = p.parse_args(argv)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(3)
    amp = device.type == "cuda" and not a.fp32
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pre = f"{a.scenario}_{a.split_name}"
    seeds = [int(s) for s in a.noise_seeds.split(",")]

    state = torch.load(a.ckpt, map_location=device, weights_only=False)
    step = state.get("step")
    if step is None:
        m = re.search(r"_ckpt_(\d+)", Path(a.ckpt).name)
        step = int(m.group(1)) if m else None
    model = LatentUNet3D(in_ch=3, base=32, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(state["ema"])
    model.eval()
    ckpt_seed, ckpt_cell = state.get("seed"), state.get("cell_id")
    if ckpt_seed is not None and int(ckpt_seed) != a.train_seed:  # provenance: refuse to label a run with the wrong seed
        raise SystemExit(f"checkpoint {a.ckpt} was trained with seed {ckpt_seed}, --train-seed says {a.train_seed}")
    del state

    own = load_set(a.latents)
    n = len(own["names"])
    paired = None
    if a.paired_latents:
        paired = load_set(a.paired_latents)
        assert paired["names"] == own["names"], "paired latents: filename order differs from own latents"
        assert (paired["labels"] == own["labels"]).all(), "paired latents: class labels differ"
        assert paired["latents"].shape == own["latents"].shape
    cl, bl = own["labels"], own["bias"]
    aligned = bl == cl
    prov = {"ckpt": str(a.ckpt), "ckpt_step": step, "ckpt_seed": ckpt_seed, "ckpt_cell_id": ckpt_cell, "ckpt_md5": md5_file(a.ckpt), "latents": str(a.latents),
            "latents_md5": md5_file(a.latents), "filenames_md5": md5_names(own["names"]),
            "paired_latents": a.paired_latents, "paired_filenames_md5": paired and md5_names(paired["names"]),
            "versions": versions(), "header": log_header("eval_real")}
    matched_idx = None
    if a.train_latents:
        tr = load_set(a.train_latents)
        if a.split_name == "val":  # S1: matched validation subset (same volumes as the CNN family)
            ag = agreement(tr["labels"], tr["bias"])
            mn = set(matched_val_names(own["names"], cl, bl, ag))
            matched_idx = np.array([i for i, f in enumerate(own["names"]) if f in mn])
            prov.update({"matched_val": {"train_agreement": ag, "n": int(len(matched_idx)),
                                         "names_md5": md5_names(sorted(mn))}})
        prov.update({"train_latents": str(a.train_latents), "n_train": len(tr["names"]),
                     "train_filenames_md5": md5_names(tr["names"]), "train_latents_md5": md5_file(a.train_latents)})
        del tr
    print(json.dumps({k: prov[k] for k in ("ckpt", "ckpt_step", "latents", "filenames_md5", "paired_latents")}
                     | {"n": n, "n_train": prov.get("n_train"), "amp": amp}, default=str), flush=True)

    summary = {"scenario": a.scenario, "subset": a.subset_tag, "draw": a.draw, "split": a.split_name, "train_seed": a.train_seed,
               "n": n, "n_pairs": a.n_pairs, "noise_seeds": seeds, "amp_fp16": amp, "fp32": a.fp32,
               "n_aligned": int(aligned.sum()), "n_conflicting": int((~aligned).sum()), **prov}
    if a.denoise_loss or a.denoise_only:
        (lt, lm), per = denoise_loss(model, own, a.denoise_pairs, amp, device)
        dl = {"step": step, "split": a.split_name, "n": n, "n_pairs": a.denoise_pairs, "draw_seed": DENOISE_SEED,
              "loss_true_label": float(lt), "loss_mean_labels": float(lm), "amp_fp16": amp, "ckpt": str(a.ckpt)}
        if matched_idx is not None:  # selection criterion: accuracy on the matched val subset, ties by lower loss
            pm, lab_m = per[matched_idx], cl[matched_idx]
            dl.update({"matched_val_n": int(len(matched_idx)), "matched_val_acc": float((pm.argmin(1) == lab_m).mean()),
                       "matched_val_loss_true_label": float(pm[np.arange(len(lab_m)), lab_m].mean()),
                       "matched_val_names_md5": prov["matched_val"]["names_md5"],
                       "matched_val_train_agreement": prov["matched_val"]["train_agreement"]})
        (out / f"{pre}_denoise_loss.json").write_text(json.dumps(dl, indent=2))
        print(json.dumps(dl), flush=True)
        summary["denoise_loss"] = dl
    if a.denoise_only:
        return 0

    rows, per_seed = [], {"own": [], "paired": []}
    failures = []
    for ns in seeds:
        t, eps = make_pairs(own["latents"].shape[1:], a.n_pairs, T_MIN, T_MAX, ns, device)
        errs = {"own": pair_errors(model, own["latents"], t, eps, amp=amp)}
        if paired is not None:
            errs["paired"], null_info = paired_errors(model, own, paired, errs["own"], bl, t, eps, amp, a.null_spot)
        tn = t.cpu().numpy().astype(np.float32)
        for img, err in errs.items():
            sc = err.astype(np.float64).mean(1)
            pred = sc.argmin(1)
            correct = (pred == cl).astype(int)
            np.savez_compressed(out / f"{pre}_{img}_noise{ns}.npz", err=err, t=tn, noise_seed=ns,
                                train_seed=a.train_seed, filenames=np.array(own["names"]))
            per_seed[img].append(metrics(correct, aligned))
            for i in range(n):
                rows.append([a.scenario, a.subset_tag, a.draw, a.train_seed, ns, a.split_name, img, own["names"][i],
                             float(sc[i, 0]), float(sc[i, 1]), int(cl[i]), int(bl[i]), int(pred[i]),
                             int(correct[i]), int(aligned[i])])
        if paired is not None:
            summary.setdefault("null_check", {})[str(ns)] = null_info
            print(f"noise {ns}: paired scoring {json.dumps(null_info)}", flush=True)
            if not null_info["ok"]:
                failures.append(ns)
        print(f"noise {ns}: " + json.dumps(per_seed["own"][-1]), flush=True)

    with open(out / f"{pre}_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        w.writerows(rows)
    summary["own"] = {"per_noise_seed": {str(s): m for s, m in zip(seeds, per_seed["own"])},
                      "mean": mean_metrics(per_seed["own"])}
    if paired is not None:
        summary["paired"] = {"per_noise_seed": {str(s): m for s, m in zip(seeds, per_seed["paired"])},
                             "mean": mean_metrics(per_seed["paired"])}
    summary.update(metrics_primary := per_seed["own"][0])  # primary: noise seed 0, own image
    summary["primary"] = {"noise_seed": seeds[0], "image_set": "own", **metrics_primary}
    (out / f"{pre}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ("own", "paired") if k in summary}, indent=2), flush=True)
    if failures:
        raise AssertionError(f"own vs paired scores differ for bias_label=0 subjects, noise seeds {failures}")

    if a.tracking:
        from src.utils.tracking import Tracker
        tracker = Tracker(out / "tracking", "beyond-pixels", f"eval_{a.scenario}_{a.split_name}",
                          params={"ckpt": a.ckpt, "n_pairs": a.n_pairs, "noise_seeds": a.noise_seeds,
                                  "train_seed": a.train_seed})
        tracker.log({f"{a.split_name}/{k}": v for k, v in summary["primary"].items()
                     if isinstance(v, float)})
        tracker.artifact(out / f"{pre}_summary.json")
        tracker.artifact(out / f"{pre}_predictions.csv")
        tracker.end()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
