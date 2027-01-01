"""Kaggle CPU kernel (no GPU quota): explanation audit of the latent-space CNN (lcnn), like for like with the diffusion audit.

Why (19 Nov): the CNN explanations (raw volumes, 135 subjects) and the diffusion explanations (latent grid,
248 subjects) are not comparable. The lcnn (small 3D ResNet on the frozen VAE latents, kaggle/latent_cnn_arms_kernel.py) works
on the SAME 3 x 22 x 27 x 20 grid as the diffusion maps, so here it is trained (biased arm AND matched no-bias control arm),
explained with integrated gradients (+ Grad-CAM) and audited on the SAME 248 bias test subjects, the same exact bias support E,
the same brain mask and the same metric code (scripts/xai_metrics.py, scripts/xai_baselines.py) as the diffusion maps.

Training is a copy of the `base` arm of kaggle/latent_cnn_arms_kernel.py (same network, optimiser, 25 epochs, z-scoring with
training statistics, matched-validation checkpoint rule; test is never used to select). Seeds and cells are the same as the
earlier lcnn runs, so the gap of every retrained run is compared with the earlier results.csv (reproduction check).
Audit model = the checkpoint selected by the matched-validation rule (the project rule, CNN protocol v2).

Explanation conventions (match src/xai/cnn_maps.py, the raw-CNN audit):
  * target f(x) = logit(class 1) - logit(class 0) (positive = disease, same sign as the diffusion map);
  * integrated gradients, midpoint rule, baseline = all-zero z-scored latent (= the training-mean latent per channel; the raw
    CNN used zero in the z-scored volume), steps 16 unless the median relative completeness residual of the first 4 bias subjects
    exceeds 0.25, then 32, then 64 (fp32 on CPU, as run_cnn.py does);
  * maps live on the latent grid directly (no pooling): `ig` signed map = sum over the 3 latent channels of IG, `abs` = sum over
    channels of |IG| (the analogue of the pooled |IG| of the raw CNN, method name `ig`); method `igsum` uses |signed channel sum|
    as its absolute map (the convention of the diffusion map, whose channels are summed before taking |.|); Grad-CAM of layer4
    (signed, upsampled), as in the raw CNN audit;
  * causal reliance R = f(own) - f(twin) in the model's own margin units; exact bias support E = squared (own - twin) raw latent
    difference summed over channels (as in the diffusion audit); subjects = all 248 test subjects with bias_label 1
    (68 conflicting, 180 aligned), twin = no_bias_test.pt (same order, asserted);
  * counterfactual patching: the k most relevant latent voxels (all channels) of the own latent replaced by the twin's, the
    pre-declared subset of src/xai/subset.py (all conflicting plus as many aligned, seed 0) intersected with bias_label 1;
  * cascading parameter randomisation on the first 16 bias subjects (own image).
The metric code is imported from the lcnn-xai-code dataset (copies of scripts/xai_metrics.py, xai_baselines.py, brain masks).

Placeholders (one line each so launch_kaggle --set works): SEEDS, CELLS, EPOCHS, MAX_WALL_MIN, SMOKE_N.
CELLS entries: [role, train file, scenario of the validation/test selection, test scenario audited, label]
  role biased: scenario near_bias / far_bias (train, val and test of that scenario); role control: scenario no_bias for the
  selection and own accuracy, but the audit scores it on the audited test scenario (the biased test images), as the diffusion
  controls are scored.
Outputs: outputs/lcnn_xai/results.csv (one row per run and rule) and outputs/lcnn_xai/<tag>/ per run (maps of the 248 bias subjects
float32, per_subject.csv, baselines.csv, blind.json, sanity.csv, provenance.json, model_best.pt).
"""

import copy
import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SEEDS = [0, 1]  # PLACEHOLDER
CELLS = [["biased", "near_bias_train.pt", "near_bias", "near_bias", "near_full"], ["control", "no_bias_train.pt", "no_bias", "near_bias", "near_full"]]  # PLACEHOLDER
EPOCHS = 25  # PLACEHOLDER
MAX_WALL_MIN = 420  # PLACEHOLDER
SMOKE_N = 0  # PLACEHOLDER: 0 = full run, N = smoke test (first N bias subjects, 1 epoch)
LR, WD, BATCH = 1e-3, 1e-4, 16
LEVELS = (2, 4, 8, 16, 32, 64, 128)
ORDERS = ("morf_signed", "lerf_signed", "morf_abs")
METHODS_PATCH = ("ig", "gradcam")
CONDS = [f"{m}:{k}" for m in METHODS_PATCH for k in ORDERS] + ["random"]
CASCADE = ("fc", "layer4", "layer3", "layer2", "layer1", "conv1+bn1")
WORK = Path("/kaggle/working")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_one(pattern):
    hits = sorted({os.path.realpath(h) for h in glob.glob(pattern, recursive=True)})
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one match for {pattern}, got {len(hits)}: {hits[:5]}")
    return Path(hits[0])


# ------------------------------------------------------------------ training (copy of the base arm of latent_cnn_arms_kernel.py)
def small_resnet():
    from monai.networks.nets.resnet import ResNet, ResNetBlock

    return ResNet(ResNetBlock, [1, 1, 1, 1], [16, 32, 64, 128], 3, 3, num_classes=2)


def load(name):
    import torch

    d = torch.load(find_one(f"/kaggle/input/**/{name}"), map_location="cpu")
    return d["latents"].float(), d["labels"].long(), d["bias_labels"].long(), list(d["filenames"])


def logits_of(m, x):
    import torch

    m.eval()
    with torch.no_grad():
        return torch.cat([m(x[i:i + 64]) for i in range(0, len(x), 64)]).float()


def groups(lg, y, b):
    ok = (lg.argmax(1) == y).float()
    al = b == y
    return float(ok.mean()), float(ok[al].mean()), float(ok[~al].mean())


def train_base(data, seed, matched_mask):
    """Base arm (dropout 0, no augmentation, no EMA, no label smoothing), identical to latent_cnn_arms_kernel.run_one.
    Returns the selected (best matched-val) model, the last-epoch model, their epochs, history and the normalisation (mu, sd)."""
    import torch
    import torch.nn.functional as F

    xt, yt, bt, nt = data["train"]
    xv, yv, bv, nv = data["val"]
    xs, ys, bs, ns = data["test"]
    mu, sd = xt.mean((0, 2, 3, 4), keepdim=True), xt.std((0, 2, 3, 4), keepdim=True) + 1e-6
    xt, xv, xs = [(v - mu) / sd for v in (xt, xv, xs)]
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = small_resnet()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, hist = None, []
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt) - BATCH + 1, BATCH):
            k = perm[i:i + BATCH]
            opt.zero_grad()
            F.cross_entropy(m(xt[k]), yt[k]).backward()
            opt.step()
        sch.step()
        lv = logits_of(m, xv)
        acc_m = float((lv.argmax(1) == yv)[matched_mask].float().mean())
        loss_m = float(F.cross_entropy(lv[matched_mask], yv[matched_mask]))
        hist.append({"epoch": ep, "val_matched_acc": round(acc_m, 4), "val_matched_loss": round(loss_m, 4)})
        if best is None or acc_m > best[0] or (acc_m == best[0] and loss_m < best[1]):
            best = (acc_m, loss_m, ep, copy.deepcopy(m))
    rows = {}
    for rule, mod, ep in (("best_matched_val", best[3], best[2]), ("last", m, EPOCHS - 1)):
        lv, ls_ = logits_of(mod, xv), logits_of(mod, xs)
        a, al, co = groups(ls_, ys, bs)
        rows[rule] = dict(epoch=ep, acc_all=a, acc_aligned=al, acc_conflicting=co, gap=al - co,
                          val_matched_acc=float((lv.argmax(1) == yv)[matched_mask].float().mean()))
    return best[3], rows, hist, (mu, sd), len(xt)


# ------------------------------------------------------------------ explanations (copies of src/xai/cnn_maps.py on the latent grid)
def margin(model, x):
    out = model(x)
    return out[:, 1] - out[:, 0]


def integrated_gradients(model, x, steps, chunk=8):
    """x: (1, 3, D, H, W) z-scored. Midpoint rule, zero baseline. Returns dict(ig (3,D,H,W), resid, delta, fx)."""
    import torch

    model.eval()
    alphas = (torch.arange(steps).float() + 0.5) / steps
    gsum = torch.zeros_like(x)
    for i in range(0, steps, chunk):
        a = alphas[i:i + chunk].view(-1, 1, 1, 1, 1)
        xi = (a * x).requires_grad_(True)
        g, = torch.autograd.grad(margin(model, xi).sum(), xi)
        gsum += g.sum(0, keepdim=True)
    ig = x * gsum / steps
    with torch.no_grad():
        fx = float(margin(model, x)); f0 = float(margin(model, torch.zeros_like(x)))
    return {"ig": ig[0].detach().numpy().astype(np.float32), "resid": float(ig.sum()) - (fx - f0), "delta": fx - f0, "fx": fx}


def grad_cam(model, x, out_shape):
    """Signed Grad-CAM of the margin at layer4, trilinearly upsampled to the latent grid (as src/xai/cnn_maps.grad_cam)."""
    import torch
    import torch.nn.functional as F

    model.eval()
    store = {}
    h = model.layer4.register_forward_hook(lambda mod, i, o: store.__setitem__("a", o))
    try:
        xi = x.clone().requires_grad_(True)
        f = margin(model, xi).sum()
        act = store["a"]
        g, = torch.autograd.grad(f, act)
    finally:
        h.remove()
    w = g.mean(dim=(2, 3, 4), keepdim=True)
    cam = (w * act.detach()).sum(1, keepdim=True)
    cam = F.interpolate(cam, size=tuple(out_shape), mode="trilinear", align_corners=False)
    return cam[0, 0].numpy().astype(np.float32)


def block_order(attr, fx, kind, rng=None):
    if kind == "random":
        return rng.permutation(attr["map"].size)
    s = np.sign(fx) if fx != 0 else 1.0
    if kind == "morf_signed":
        return np.argsort(-(s * attr["map"]).ravel(), kind="stable")
    if kind == "lerf_signed":
        return np.argsort((s * attr["map"]).ravel(), kind="stable")
    if kind == "morf_abs":
        return np.argsort(-attr["abs"].ravel(), kind="stable")
    raise ValueError(kind)


def patched_margins(model, x_own, x_pair, order):
    import torch

    gshape = tuple(x_own.shape[2:])
    out = []
    with torch.no_grad():
        for k in LEVELS:
            m = torch.zeros(int(np.prod(gshape)), dtype=torch.bool)
            m[torch.from_numpy(np.ascontiguousarray(order[:k]))] = True
            out.append(float(margin(model, torch.where(m.view(1, 1, *gshape), x_pair, x_own))))
    return out


def randomize_(model, upto, seed=0):
    import torch

    torch.manual_seed(seed)
    for name in CASCADE[:upto + 1]:
        for part in name.split("+"):
            for mod in getattr(model, part).modules():
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
                if hasattr(mod, "reset_running_stats"):
                    mod.reset_running_stats()


def choose_subset(labels, bias, seed=0):
    """Same function as src/xai/subset.py (pre-declared subset: all conflicting plus as many aligned, fixed seed)."""
    labels, bias = np.asarray(labels), np.asarray(bias)
    conf, ali = np.where(labels != bias)[0], np.where(labels == bias)[0]
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([conf, rng.choice(ali, size=min(len(conf), len(ali)), replace=False)]))


# ------------------------------------------------------------------ audit of one trained model
def audit(model, mu, sd, own, pair, tag, out_dir, X, XB, XR10, brain_all, brain_row, dgrid, lat_raw, lat_row, smoke_n):
    import pandas as pd
    import torch
    from scipy.stats import spearmanr

    x_own_raw, labels, bias, names = own
    x_pair_raw = pair
    zo, zp = (x_own_raw - mu) / sd, (x_pair_raw - mu) / sd
    model.eval()
    bidx = np.where(bias.numpy() == 1)[0]
    if smoke_n:
        bidx = bidx[:smoke_n]
    N = len(bidx)
    grid = tuple(zo.shape[2:])
    t0 = time.time()
    # twin shift over ALL test subjects (forward only) and over the bias subjects, in SD of the twin margins
    with torch.no_grad():
        fo_all = torch.cat([margin(model, zo[i:i + 64]) for i in range(0, len(zo), 64)]).numpy()
        fp_all = torch.cat([margin(model, zp[i:i + 64]) for i in range(0, len(zp), 64)]).numpy()
    bi = bias.numpy() == 1
    twin_all = float((fo_all - fp_all).mean() / fp_all.std())
    twin_bias = float((fo_all[bi] - fp_all[bi]).mean() / fp_all[bi].std())
    flip_bias = float((np.sign(fo_all[bi]) != np.sign(fp_all[bi])).mean())
    # calibration of the IG steps on the first 4 bias subjects
    steps, calib = None, []
    for st in (16, 32, 64):
        rel = []
        for i in bidx[:4]:
            r = integrated_gradients(model, zo[i:i + 1], st)
            rel.append(abs(r["resid"]) / max(abs(r["delta"]), 1e-6))
        med = float(np.median(rel))
        calib.append({"steps": st, "median_rel_resid": med})
        log(f"{tag}: IG calibration steps {st}: median rel residual {med:.3f}")
        if med <= 0.25:
            steps = st
            break
    if steps is None:
        steps = 64
        log(f"{tag}: WARNING completeness residual above 0.25 even at 64 steps; continuing with 64 and flagging")
    sub = choose_subset(labels.numpy(), bias.numpy(), 0)
    sub = set(int(i) for i in sub if bias[i] == 1)
    rec = {k: [] for k in ("ig_own", "abs_own", "cam_own", "fx_own", "fx_paired", "resid", "delta", "bias_energy", "patch")}
    for j, i in enumerate(bidx):
        xo, xp = zo[i:i + 1], zp[i:i + 1]
        r = integrated_gradients(model, xo, steps)
        cam = grad_cam(model, xo, grid)
        igm = r["ig"].sum(0)
        rec["ig_own"].append(igm); rec["abs_own"].append(np.abs(r["ig"]).sum(0)); rec["cam_own"].append(cam)
        rec["fx_own"].append(float(fo_all[i])); rec["fx_paired"].append(float(fp_all[i])); rec["resid"].append(r["resid"]); rec["delta"].append(r["delta"])
        rec["bias_energy"].append(((x_own_raw[i] - x_pair_raw[i]) ** 2).sum(0).numpy().astype(np.float32))
        curves = np.full((len(CONDS), len(LEVELS)), np.nan, dtype=np.float32)
        if int(i) in sub:
            rng = np.random.default_rng(1000 + int(i))
            attrs = {"ig": {"map": igm, "abs": rec["abs_own"][-1]}, "gradcam": {"map": cam, "abs": np.abs(cam)}}
            for ki, cond in enumerate(CONDS):
                if cond == "random":
                    order = block_order(attrs["ig"], r["fx"], "random", rng)
                else:
                    mth, kind = cond.split(":")
                    order = block_order(attrs[mth], r["fx"], kind)
                curves[ki] = patched_margins(model, xo, xp, order)
        rec["patch"].append(curves)
        if (j + 1) % 50 == 0:
            log(f"{tag}: maps {j + 1}/{N} ({time.time() - t0:.0f}s)")
    arr = {k: np.array(v) for k, v in rec.items()}
    # the first 16 bias subjects: cascading parameter randomisation
    san_rows = []
    nsan = min(16, N)
    base_maps = arr["ig_own"][:nsan]
    base_cam = arr["cam_own"][:nsan]
    for upto, lev in enumerate(CASCADE):
        rm = copy.deepcopy(model)
        randomize_(rm, upto, seed=0)
        rm.eval()
        sims_ig, sims_cam = [], []
        for k in range(nsan):
            i = bidx[k]
            msk = brain_all[brain_row[names[i]]].ravel()
            rr = integrated_gradients(rm, zo[i:i + 1], max(4, steps // 2))["ig"].sum(0)
            cc = grad_cam(rm, zo[i:i + 1], grid)
            sims_ig.append(spearmanr(np.abs(rr).ravel()[msk], np.abs(base_maps[k]).ravel()[msk]).statistic)
            sims_cam.append(spearmanr(np.abs(cc).ravel()[msk], np.abs(base_cam[k]).ravel()[msk]).statistic)
        san_rows.append({"method": "ig", "randomised_upto": lev, "median_abs_spearman": float(np.nanmedian(sims_ig))})
        san_rows.append({"method": "gradcam", "randomised_upto": lev, "median_abs_spearman": float(np.nanmedian(sims_cam))})
    pd.DataFrame(san_rows).to_csv(out_dir / "sanity.csv", index=False)
    # bundle in the format of scripts/xai_metrics.py (bias subjects only: identical to what per_subject_table and analyse_bundle read)
    G = int(np.prod(grid))
    nm = [names[i] for i in bidx]
    lab, bia = labels.numpy()[bidx], bias.numpy()[bidx]
    methods = {"ig": arr["ig_own"].reshape(N, G), "igsum": arr["ig_own"].reshape(N, G), "gradcam": arr["cam_own"].reshape(N, G)}
    abs_over = {"ig": arr["abs_own"].reshape(N, G)}
    b = {"family": "lcnn", "tag": tag, "names": nm, "labels": lab, "bias": bia, "R": (arr["fx_own"] - arr["fx_paired"]).astype(np.float64),
         "methods": methods, "abs_over": abs_over, "E": arr["bias_energy"].reshape(N, G),
         "patch": {"curves": arr["patch"], "conds": CONDS, "s_own": arr["fx_own"], "s_pair": arr["fx_paired"], "subjects": np.arange(N)},
         "sanity": None, "score_own": arr["fx_own"]}
    ps = X.per_subject_table(b).reset_index()
    ps["E"] = ps["name"].map(dict(zip(nm, b["E"].sum(1))))
    sdv = np.array([XR10.parse_name(n) for n in ps["name"]])
    ps["S"], ps["D"] = sdv[:, 0], sdv[:, 1]
    ps.to_csv(out_dir / "per_subject.csv", index=False)
    log(f"{tag}: per-subject metrics done ({len(ps)} subjects, {time.time() - t0:.0f}s)")
    df, blind = XB.analyse_bundle(b, brain_all, brain_row, lat_raw, lat_row, dgrid)
    df.to_csv(out_dir / "baselines.csv")
    (out_dir / "blind.json").write_text(json.dumps(blind, indent=1))
    np.savez_compressed(out_dir / "lcnn_maps.npz", ig_own=arr["ig_own"], abs_own=arr["abs_own"], cam_own=arr["cam_own"], fx_own=arr["fx_own"],
                        fx_paired=arr["fx_paired"], bias_energy=arr["bias_energy"], patch=arr["patch"], conds=np.array(CONDS),
                        levels=np.array(LEVELS), names=np.array(nm), labels=lab, bias=bia, resid=arr["resid"], delta=arr["delta"])
    rel = np.abs(arr["resid"]) / np.maximum(np.abs(arr["delta"]), 1e-6)
    return {"n_bias_subjects": N, "n_conflicting": int((lab != bia).sum()), "ig_steps": steps, "calibration": calib,
            "median_rel_resid": float(np.median(rel)), "max_rel_resid": float(rel.max()), "twin_shift_z_all_subjects": twin_all,
            "twin_shift_z_bias_subjects": twin_bias, "flip_fraction_bias_subjects": flip_bias,
            "R_mean": float(b["R"].mean()), "R_sd": float(b["R"].std()), "minutes_audit": round((time.time() - t0) / 60, 1)}


def main():
    import torch

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1"], check=True)
    root = find_one("/kaggle/input/**/simba_files.json").parents[2]
    sys.path.insert(0, str(root))
    from src.data.matched_val import agreement, matched_val_names

    code = find_one("/kaggle/input/**/lcnn_xai_code_marker.txt").parent
    sys.path.insert(0, str(code / "scripts"))
    import xai_baselines as XB
    import xai_metrics as X
    import xai_report_v10 as XR10

    torch.set_num_threads(os.cpu_count() or 4)
    log(f"cpus {os.cpu_count()} torch {torch.__version__} threads {torch.get_num_threads()} smoke {SMOKE_N}")
    out_root = WORK / "outputs" / "lcnn_xai"
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "results.csv"
    fields = ["tag", "role", "location", "scenario", "seed", "rule", "epoch", "acc_all", "acc_aligned", "acc_conflicting", "gap_points",
              "val_matched_acc", "n_train", "minutes_train"]
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()
    brain_all, brain_row, dgrid = X._BR["brain"], X.BRAIN_ROW, XB.disease_grid()
    cache = {}
    t_start = time.time()
    for seed in SEEDS:
        for role, train_file, scen, test_scen, label in CELLS:
            if (time.time() - t_start) / 60 > MAX_WALL_MIN:
                log("wall limit reached, stopping cleanly")
                return 0
            tag = f"{label}_{role}_s{seed}"
            out_dir = out_root / tag
            out_dir.mkdir(parents=True, exist_ok=True)
            for s in {scen, test_scen}:
                if s not in cache:
                    cache[s] = {"val": load(f"{s}_val.pt"), "test": load(f"{s}_test.pt")}
            if "no_bias" not in cache:
                cache["no_bias"] = {"val": load("no_bias_val.pt"), "test": load("no_bias_test.pt")}
            data = {"val": cache[scen]["val"], "test": cache[scen]["test"], "train": load(train_file)}
            agree = agreement(data["train"][1].numpy(), data["train"][2].numpy())
            v = data["val"]
            keep = set(matched_val_names(v[3], v[1].numpy(), v[2].numpy(), agree))
            mmask = torch.tensor([n in keep for n in v[3]])
            t0 = time.time()
            model, rows, hist, (mu, sd), ntrain = train_base(data, seed, mmask)
            mins = round((time.time() - t0) / 60, 2)
            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fields)
                for rule, r in rows.items():
                    w.writerow(dict(tag=tag, role=role, location=label, scenario=scen, seed=seed, rule=rule, epoch=r["epoch"], acc_all=round(r["acc_all"], 4),
                                    acc_aligned=round(r["acc_aligned"], 4), acc_conflicting=round(r["acc_conflicting"], 4),
                                    gap_points=round(100 * r["gap"], 2), val_matched_acc=round(r["val_matched_acc"], 4), n_train=ntrain, minutes_train=mins))
            b_ = rows["best_matched_val"]
            log(f"{tag}: trained in {mins} min, selected epoch {b_['epoch']} acc {b_['acc_all']:.3f} gap {100 * b_['gap']:+.1f}")
            torch.save({"model": model.state_dict(), "mu": mu, "sd": sd, "epoch": b_["epoch"], "seed": seed, "train_file": train_file}, out_dir / "model_best.pt")
            tx = cache[test_scen]["test"]
            pair = cache["no_bias"]["test"]
            assert pair[3] == tx[3], "paired no_bias test order differs from the audited test order"
            lat_raw = tx[0]
            lat_row = {str(n): i for i, n in enumerate(tx[3])}
            info = audit(model, mu, sd, (tx[0], tx[1], tx[2], tx[3]), pair[0], tag, out_dir, X, XB, XR10, brain_all, brain_row, dgrid, lat_raw, lat_row, SMOKE_N)
            info.update({"tag": tag, "role": role, "location": label, "seed": seed, "train_file": train_file, "audited_test": test_scen, "selected_epoch": b_["epoch"],
                         "gap_points_own_scenario": round(100 * b_["gap"], 2), "history": hist, "epochs": EPOCHS,
                         "minutes_train": mins, "torch": torch.__version__, "numpy": np.__version__})
            (out_dir / "provenance.json").write_text(json.dumps(info, indent=1))
            log(f"{tag}: audit done, twin shift (bias subjects) {info['twin_shift_z_bias_subjects']:+.2f} SD, steps {info['ig_steps']}, median rel resid {info['median_rel_resid']:.3f}")
            print("RESULT_JSON " + json.dumps({"tag": tag, "gap": round(100 * b_["gap"], 2), "twin_z": round(info["twin_shift_z_bias_subjects"], 3)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
