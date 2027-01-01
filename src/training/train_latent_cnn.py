"""3D ResNet-18 on VAE latents (3x22x27x20). Epoch chosen by val acc only. Resumable via results.csv."""
import csv, sys, time, json, argparse
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from monai.networks.nets.resnet import ResNet, ResNetBlock

def small_resnet(in_ch=3, n_classes=2):  # narrow 3D ResNet (widths 16-128, 1 block/stage); full R18 was ~250 s/epoch on CPU
    return ResNet(ResNetBlock, [1, 1, 1, 1], [16, 32, 64, 128], 3, in_ch, num_classes=n_classes)

import os; torch.set_num_threads(int(os.environ.get("NT", 1)))
L, S = "data/latents/", "data/latents_subsets/"
CELLS = {  # train file, scenario for val/test
    "near_bias_full": (L + "near_bias_train.pt", "near_bias"),
    "near_bias_r0.95": (S + "near_bias_r0.95_train.pt", "near_bias"),
    "near_bias_r0.80": (S + "near_bias_r0.80_train.pt", "near_bias"),
    "no_bias_full": (L + "no_bias_train.pt", "no_bias"),
    "no_bias_n740": ("data/latents_nobias_n740/no_bias_train.pt", "no_bias"),
}
OUT = Path("outputs/latent_cnn"); CSV = OUT / "results.csv"
FIELDS = ["cell", "seed", "epochs", "sel_epoch", "val_acc", "acc_all", "acc_aligned", "acc_conflicting", "gap",
          "final_acc_all", "final_aligned", "final_conflicting", "final_gap", "n_train", "secs"]

def ld(p): d = torch.load(p); return d["latents"].float(), d["labels"].long(), d["bias_labels"].long()

@torch.no_grad()
def pred(m, x):
    m.eval(); return torch.cat([m(x[i:i+64]).argmax(1) for i in range(0, len(x), 64)])

def metrics(p, y, b):
    al = b == y; c = lambda k: (p[k] == y[k]).float().mean().item() * 100
    a, g = c(al), c(~al)
    return c(torch.ones_like(y, dtype=torch.bool)), a, g, a - g

def run(cell, seed, epochs):
    trf, sc = CELLS[cell]; t0 = time.time()
    xt, yt, _ = ld(trf); xv, yv, _ = ld(f"{L}{sc}_val.pt"); xs, ys, bs = ld(f"{L}{sc}_test.pt")
    mu, sd = xt.mean((0, 2, 3, 4), keepdim=True), xt.std((0, 2, 3, 4), keepdim=True) + 1e-6
    xt, xv, xs = [(v - mu) / sd for v in (xt, xv, xs)]
    torch.manual_seed(seed); np.random.seed(seed)
    m = small_resnet()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = None; bs_ = 16
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(xt))
        for i in range(0, len(xt) - bs_ + 1, bs_):
            k = perm[i:i+bs_]; opt.zero_grad(); F.cross_entropy(m(xt[k]), yt[k]).backward(); opt.step()
        sch.step()
        va = (pred(m, xv) == yv).float().mean().item()
        if best is None or va > best[0]:  # val acc only; first max wins
            best = (va, ep, metrics(pred(m, xs), ys, bs))
    fin = metrics(pred(m, xs), ys, bs)
    return dict(cell=cell, seed=seed, epochs=epochs, sel_epoch=best[1], val_acc=round(best[0], 4),
                **{k: round(v, 2) for k, v in zip(["acc_all", "acc_aligned", "acc_conflicting", "gap"], best[2])},
                **{k: round(v, 2) for k, v in zip(["final_acc_all", "final_aligned", "final_conflicting", "final_gap"], fin)},
                n_train=len(xt), secs=int(time.time() - t0))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS)); ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", default="25"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if CSV.exists(): done = {(r["cell"], r["seed"], r["epochs"]) for r in csv.DictReader(open(CSV))}
    else: csv.DictWriter(open(CSV, "w"), FIELDS).writeheader()
    for e in map(int, a.epochs.split(",")):
        for c in a.cells.split(","):
            for s in map(int, a.seeds.split(",")):
                if (c, str(s), str(e)) in done: continue
                r = run(c, s, e); print(r, flush=True)
                with open(CSV, "a", newline="") as f: csv.DictWriter(f, FIELDS).writerow(r)
