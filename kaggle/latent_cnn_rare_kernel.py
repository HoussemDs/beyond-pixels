"""Rare-group size experiment (analysis-plan amendment 4 Dec 14:10): copy of latent_cnn_arms_kernel.py with arm `balanced` and training
sets built in the kernel: 360 + 360 aligned subjects plus RARE_K per rare group (CELLS train file "RARE:<k>"), nested over k.
Also a logistic probe, plain and group weighted, 20 subject draws. Original docstring follows.

Kaggle CPU kernel (no GPU quota): regularised CNN arms on the frozen VAE latents (compression and
pretraining control, same arms as the raw-volume CNN).

Question it answers: is the diffusion model's smaller gap (vs the base CNN) due to the diffusion scoring rule, or just to
the compressed latent input? A small 3D ResNet is trained on the SAME latents, subsets and matched no_bias controls, in the
five pre-declared arms (docs/analysis-plan.md 14 Nov): base, dropout 0.3, aug (latent augmentation identical to the
diffusion `aug light`: sub-voxel shift up to 3 mm = 3/8 latent voxel, intensity scale 1 +- 5%, noise 2% of the latent std,
no flips), stab (EMA 0.98 + label smoothing 0.1), all. Selection rule = the project rule: best accuracy on the MATCHED
validation set (ties: lower loss), last epoch as sensitivity; test is scored once at the end and never used to select.
DELIBERATE DIFFERENCE from the raw CNN (15 Nov): for the EMA arms the BatchNorm running statistics are recomputed on clean
TRAIN latents with the EMA weights before every evaluation, because the raw CNN copied them from the live model (suspected
cause of the arm `all` seeds 2 and 3 failing, see kaggle/bn_ema_diag_kernel.py). Descriptive control: narrow ResNet, own
optimiser and epoch count (not an exact ablation of the diffusion model).

Placeholders: SEEDS, CELLS (list of [scenario, train file, subset label, draw]), ARMS, EPOCHS, MAX_WALL_MIN.
Outputs: outputs/latent_cnn_arms/results.csv (one row per run: arm, scenario, subset, draw, seed, rule, accuracies, gap) and
runs/<scenario>_<subset>_d<draw>_<arm>_s<seed>.npz (per-subject logits: val own, test own, test paired no_bias).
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
RARE_K = 9  # PLACEHOLDER: subjects per rare group
PROBE_DRAWS = 20
ARMS = ["base", "balanced"]  # PLACEHOLDER
EPOCHS = 25  # PLACEHOLDER
MAX_WALL_MIN = 660  # PLACEHOLDER
LR, WD, BATCH = 1e-3, 1e-4, 16
WORK = Path("/kaggle/working")
ARM_CFG = {"base": dict(dropout=0.0, aug=False, ema=0.0, ls=0.0), "dropout": dict(dropout=0.3, aug=False, ema=0.0, ls=0.0),
           "aug": dict(dropout=0.0, aug=True, ema=0.0, ls=0.0), "stab": dict(dropout=0.0, aug=False, ema=0.98, ls=0.1),
           "all": dict(dropout=0.3, aug=True, ema=0.98, ls=0.1),
           # 22 Nov additions (analysis-plan amendment 22 Nov): pairs of regularisers, GroupNorm (no BatchNorm statistics at all,
           # so no EMA/BN interaction), other batch sizes. Same optimiser, epochs, selection rule as the five original arms.
           "augdrop": dict(dropout=0.3, aug=True, ema=0.0, ls=0.0), "augstab": dict(dropout=0.0, aug=True, ema=0.98, ls=0.1),
           "dropstab": dict(dropout=0.3, aug=False, ema=0.98, ls=0.1),
           "base_gn": dict(dropout=0.0, aug=False, ema=0.0, ls=0.0, norm="group"),
           "all_gn": dict(dropout=0.3, aug=True, ema=0.98, ls=0.1, norm="group"),
           "base_b4": dict(dropout=0.0, aug=False, ema=0.0, ls=0.0, batch=4),
           "base_b64": dict(dropout=0.0, aug=False, ema=0.0, ls=0.0, batch=64),
           "balanced": dict(dropout=0.0, aug=False, ema=0.0, ls=0.0, balance=True)}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one match for {pattern}, got {len(hits)}: {hits[:5]}")
    return Path(hits[0])


def small_resnet(dropout, norm="batch"):
    import torch.nn as nn
    from monai.networks.nets.resnet import ResNet, ResNetBlock

    m = ResNet(ResNetBlock, [1, 1, 1, 1], [16, 32, 64, 128], 3, 3, num_classes=2,
               norm="batch" if norm == "batch" else ("group", {"num_groups": 8}))
    if dropout > 0:
        m.fc = nn.Sequential(nn.Dropout(dropout), m.fc)
    return m


def latent_augment(x0, shift, scale, noise, noise_sd):
    """Same function as src/training/train_diffusion.py:latent_augment (copied: code-v2 predates it)."""
    import torch.nn.functional as F

    B, _, D, H, W = x0.shape
    import torch

    theta = torch.zeros(B, 3, 4)
    theta[:, :, :3] = torch.eye(3)
    theta[:, 0, 3] = shift[:, 2] * 2.0 / W
    theta[:, 1, 3] = shift[:, 1] * 2.0 / H
    theta[:, 2, 3] = shift[:, 0] * 2.0 / D
    grid = F.affine_grid(theta, list(x0.shape), align_corners=True)
    out = F.grid_sample(x0.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out * scale.view(B, 1, 1, 1, 1) + noise_sd * noise


def load(name):
    import torch

    d = torch.load(find_one(f"/kaggle/input/**/{name}"), map_location="cpu")
    return d["latents"].float(), d["labels"].long(), d["bias_labels"].long(), list(d["filenames"])


def logits_of(m, x):
    import torch

    m.eval()
    with torch.no_grad():
        return torch.cat([m(x[i:i + 64]) for i in range(0, len(x), 64)]).float()


def recompute_bn(m, xt, bs=None):
    """BatchNorm running statistics of model m on clean train latents (cumulative average, batch like training)."""
    import torch
    import torch.nn as nn

    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats(); mod.momentum = None
    bs = bs or BATCH
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.Dropout):
            mod.eval()
    with torch.no_grad():
        for i in range(0, len(xt) - bs + 1, bs):
            m(xt[i:i + bs])
    m.eval()


def groups(lg, y, b):
    ok = (lg.argmax(1) == y).float()
    al = b == y
    return float(ok.mean()), float(ok[al].mean()), float(ok[~al].mean())


def run_one(scen, train_file, subset, draw, arm, seed, data, matched_mask_fn):
    import torch
    import torch.nn.functional as F

    cfg = ARM_CFG[arm]
    xt, yt, bt, nt = data["train"]
    xv, yv, bv, nv = data["val"]
    xs, ys, bs, ns = data["test"]
    xp = data.get("paired")
    mu, sd = xt.mean((0, 2, 3, 4), keepdim=True), xt.std((0, 2, 3, 4), keepdim=True) + 1e-6
    xt, xv, xs = [(v - mu) / sd for v in (xt, xv, xs)]
    xp = (xp - mu) / sd if xp is not None else None
    mmask = matched_mask_fn(nv)
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = small_resnet(cfg["dropout"], cfg.get("norm", "batch"))
    bsz = cfg.get("batch", BATCH)
    ema = copy.deepcopy(m) if cfg["ema"] > 0 else None
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best = None
    hist = []

    def eval_model():
        if ema is None:
            return m
        e = copy.deepcopy(ema)
        recompute_bn(e, xt, bsz)
        return e

    for ep in range(EPOCHS):
        m.train()
        if cfg.get("balance"):
            g = (2 * yt + bt).long()
            w = 1.0 / torch.bincount(g, minlength=4).double()[g]
            perm = torch.multinomial(w, len(xt), replacement=True, generator=gen)
        else:
            perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt) - bsz + 1, bsz):
            k = perm[i:i + bsz]
            xb = xt[k]
            if cfg["aug"]:
                shift = (torch.rand(len(k), 3, generator=gen) * 2 - 1) * 0.375
                scale = 1.0 + 0.05 * torch.randn(len(k), generator=gen)
                xb = latent_augment(xb, shift, scale, torch.randn(xb.shape, generator=gen), 0.02)
            opt.zero_grad()
            F.cross_entropy(m(xb), yt[k], label_smoothing=cfg["ls"]).backward()
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), m.parameters()):
                        pe.mul_(cfg["ema"]).add_(p.detach(), alpha=1 - cfg["ema"])
        sch.step()
        em = eval_model()
        lv = logits_of(em, xv)
        acc_m = float((lv.argmax(1) == yv)[mmask].float().mean())
        loss_m = float(F.cross_entropy(lv[mmask], yv[mmask]))
        hist.append({"epoch": ep, "val_matched_acc": round(acc_m, 4), "val_matched_loss": round(loss_m, 4)})
        if best is None or acc_m > best[0] or (acc_m == best[0] and loss_m < best[1]):
            best = (acc_m, loss_m, ep, copy.deepcopy(em))
        last = em
    rows = {}
    out = {}
    for rule, mod, ep in (("best_matched_val", best[3], best[2]), ("last", last, EPOCHS - 1)):
        lv, ls_ = logits_of(mod, xv), logits_of(mod, xs)
        a, al, co = groups(ls_, ys, bs)
        rows[rule] = dict(epoch=ep, acc_all=a, acc_aligned=al, acc_conflicting=co, gap=al - co,
                          val_matched_acc=float((lv.argmax(1) == yv)[mmask].float().mean()))
        out[rule] = {"val": lv.numpy(), "test": ls_.numpy(), "paired": logits_of(mod, xp).numpy() if xp is not None else None}
    return rows, out, hist, (nv, ns), (yv.numpy(), ys.numpy(), bs.numpy())


def rare_subset(full, k, draw):
    x, y, b, n = full
    rng = np.random.default_rng(1000 + draw)
    take = []
    for c in (0, 1):
        for v in (0, 1):
            idx = np.flatnonzero((y.numpy() == c) & (b.numpy() == v))
            idx = rng.permutation(idx)
            want = 360 if c == v else k
            assert len(idx) >= want, (c, v, len(idx), want)
            take.append(idx[:want])
    take = np.sort(np.concatenate(take))
    t = torch_.from_numpy(take)
    return x[t], y[t], b[t], [n[i] for i in take]


def probe(full, test, k, path):
    from sklearn.linear_model import LogisticRegression

    xs, ys, bs, _ = test
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "draw", "weighting", "acc", "gap_points", "worst_group"])
        for draw in range(PROBE_DRAWS):
            x, y, b, _ = rare_subset(full, k, draw)
            X = x.reshape(len(x), -1).numpy().astype(np.float32)
            mu, sd = X.mean(0), X.std(0) + 1e-6
            X, T = (X - mu) / sd, (xs.reshape(len(xs), -1).numpy().astype(np.float32) - mu) / sd
            g = (2 * y + b).numpy()
            for name, sw in (("plain", None), ("balanced", (len(g) / 4) / np.bincount(g, minlength=4)[g])):
                m = LogisticRegression(C=0.01, max_iter=1000).fit(X, y.numpy(), sample_weight=sw)
                ok = m.predict(T) == ys.numpy()
                al = (bs == ys).numpy()
                wg = min(ok[(ys.numpy() == c) & (bs.numpy() == v)].mean() for c in (0, 1) for v in (0, 1))
                w.writerow([k, draw, name, round(float(ok.mean()), 4), round(100 * float(ok[al].mean() - ok[~al].mean()), 2), round(100 * float(wg), 2)])
            f.flush()
            log(f"probe k={k} draw {draw} done")


def main():
    import torch

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1"], check=True)
    root = find_one("/kaggle/input/**/simba_files.json").parents[2]
    sys.path.insert(0, str(root))
    from src.data.matched_val import agreement, matched_val_names
    global torch_
    torch_ = torch
    full = load("near_bias_train.pt")
    CELLS = [["near_bias", f"RARE:{RARE_K}:{d}", f"k{RARE_K}", d] for d in (0, 1, 2)]

    torch.set_num_threads(os.cpu_count() or 4)
    log(f"cpus {os.cpu_count()} torch {torch.__version__} threads {torch.get_num_threads()}")
    out_dir = WORK / "outputs" / "latent_cnn_arms"
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    fields = ["scenario", "subset", "draw", "arm", "seed", "rule", "epoch", "acc_all", "acc_aligned", "acc_conflicting",
              "gap_points", "val_matched_acc", "n_train", "minutes"]
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()
    cache = {}
    probe(full, load("near_bias_test.pt"), RARE_K, out_dir / "probe.csv")
    t_start = time.time()
    for seed in SEEDS:
        for scen, train_file, subset, draw in CELLS:
            if scen not in cache:
                cache[scen] = {"val": load(f"{scen}_val.pt"), "test": load(f"{scen}_test.pt")}
                if scen != "no_bias":
                    pl = load("no_bias_test.pt")
                    assert pl[3] == cache[scen]["test"][3], "paired no_bias test order differs from own test order"
                    cache[scen]["paired"] = pl[0]
            data = dict(cache[scen])
            data["train"] = rare_subset(full, RARE_K, draw)
            agree = agreement(data["train"][1].numpy(), data["train"][2].numpy())

            def mm(nv, agree=agree, data=data):
                v = data["val"]
                keep = set(matched_val_names(v[3], v[1].numpy(), v[2].numpy(), agree))
                return torch.tensor([n in keep for n in nv])

            for arm in ARMS:
                if (time.time() - t_start) / 60 > MAX_WALL_MIN:
                    log("wall limit reached, stopping cleanly")
                    return 0
                t0 = time.time()
                rows, preds, hist, (nv, ns), (yv, ys, bs) = run_one(scen, train_file, subset, draw, arm, seed, data, mm)
                mins = round((time.time() - t0) / 60, 2)
                with open(csv_path, "a", newline="") as f:
                    w = csv.DictWriter(f, fields)
                    for rule, r in rows.items():
                        w.writerow(dict(scenario=scen, subset=subset, draw=draw, arm=arm, seed=seed, rule=rule, epoch=r["epoch"],
                                        acc_all=round(r["acc_all"], 4), acc_aligned=round(r["acc_aligned"], 4),
                                        acc_conflicting=round(r["acc_conflicting"], 4), gap_points=round(100 * r["gap"], 2),
                                        val_matched_acc=round(r["val_matched_acc"], 4), n_train=len(data["train"][0]), minutes=mins))
                np.savez_compressed(out_dir / "runs" / f"{scen}_{subset}_d{draw}_{arm}_s{seed}.npz",
                                    test_filenames=np.array(ns), val_filenames=np.array(nv), test_label=ys, test_bias=bs, val_label=yv,
                                    **{f"{rule}_{k}": v for rule, d in preds.items() for k, v in d.items() if v is not None},
                                    history=json.dumps(hist))
                b = rows["best_matched_val"]
                log(f"{scen} {subset} d{draw} arm {arm} seed {seed}: sel epoch {b['epoch']} acc {b['acc_all']:.3f} "
                    f"gap {100 * b['gap']:+.1f} | last acc {rows['last']['acc_all']:.3f} gap {100 * rows['last']['gap']:+.1f} ({mins} min)")
                print("RESULT_JSON " + json.dumps({"latent_arm": arm, "scenario": scen, "subset": subset, "seed": seed,
                                                   "gap": round(100 * b["gap"], 2), "acc": round(b["acc_all"], 4)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
