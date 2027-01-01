"""Level 1b of the 3 Dec amendment: readout refit of the diffusion classifier on 512 features (8 noise-level bins x a
4x4x4 spatial grid of the class-0 minus class-1 squared v-error), the same feature count as the CNN last-layer refit.

Eval only. Inputs: the code dataset (src/), the checkpoint dataset (models.json, EMA weights, dfr_kernel.py) and the
latents datasets. One worker per GPU, models split by index. Noise seed 0, 64 shared (t, eps) pairs, fp16, exactly the
pairs of src/eval_real.py; the plain scalar errors are saved too so that they can be compared with the published ones.
The head is fit_dfr of dfr_kernel.py, unchanged: natural VAL only; test own and twin images scored once."""
import csv, glob, importlib.util, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

SMOKE = False  # PLACEHOLDER
MODEL_FILTER = ""  # PLACEHOLDER: comma list of substrings of the model id; "" = all
MAX_WALL_MIN = 0  # PLACEHOLDER: do not start a model after this many minutes (0 = off)
WORK = Path("/kaggle/working")
GRID, BINS, N_PAIRS, NOISE = 4, 8, 64, 0
T0 = time.time()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def one(pattern):
    hits = sorted({os.path.realpath(h) for h in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)})
    if not hits:
        raise SystemExit(f"missing input {pattern}")
    return Path(hits[0])


def features(torch, model, latents, t, eps, device):
    """Returns (feat [N, BINS, GRID^3], err [N, n_pairs, 2])."""
    import torch.nn.functional as F

    x0 = latents.float().to(device)
    n = x0.shape[0]
    order = torch.argsort(t)
    bin_of = torch.empty(len(t), dtype=torch.long)
    bin_of[order.cpu()] = torch.arange(len(t)) * BINS // len(t)
    feat = torch.zeros(n, BINS, GRID ** 3, device=device, dtype=torch.float64)
    err = torch.zeros(n, len(t), 2, device=device)
    amp = device.type == "cuda"
    with torch.no_grad():
        for i in range(len(t)):
            a, s = np.cos(np.pi / 2 * float(t[i])), np.sin(np.pi / 2 * float(t[i]))
            for st in range(0, n, 8):
                xb = x0[st:st + 8]
                nb = xb.shape[0]
                x_t = a * xb + s * eps[i]
                v = a * eps[i] - s * xb
                y = torch.arange(2, device=device).repeat_interleave(nb)
                tb = torch.full((nb * 2,), float(t[i]), device=device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    pred = model(x_t.repeat(2, 1, 1, 1, 1), tb, y)
                sq = (pred.float() - v.repeat(2, 1, 1, 1, 1)) ** 2
                err[st:st + nb, i] = sq.flatten(1).mean(1).view(2, nb).T
                pooled = F.adaptive_avg_pool3d(sq.mean(1, keepdim=True), GRID).flatten(1)
                feat[st:st + nb, int(bin_of[i])] += (pooled[:nb] - pooled[nb:]).double() / (len(t) // BINS)
    return feat.cpu().numpy().astype(np.float32), err.cpu().numpy()


def worker(wid, nw):
    import torch

    cfg = json.loads(os.environ["SR_CFG"])
    root, cd = Path(cfg["root"]), Path(cfg["ckpt_root"])
    sys.path.insert(0, str(root))
    from src.models.latent_unet import LatentUNet3D
    from src.scoring.diffusion_scorer import make_pairs

    spec = importlib.util.spec_from_file_location("dfr", cd / "dfr_kernel.py")
    dfr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dfr)
    tabs = {s: {r["filename"]: r for r in csv.DictReader(open(root / "src" / "data" / "splits" / f"{s}.csv"))} for s in ("val", "test")}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows, preds = [], []
    models = json.load(open(cd / "models.json"))["models"]
    for j, m in enumerate(models):
        if j % nw != wid:
            continue
        if MAX_WALL_MIN and (time.time() - T0) / 60 > MAX_WALL_MIN:
            rows.append({"model": m["id"], "head": "skipped_wall_clock"})
            continue
        t_m = time.time()
        state = torch.load(cd / m["file"], map_location=device, weights_only=False)
        model = LatentUNet3D(in_ch=3, base=32, num_classes=2).to(device)
        model.load_state_dict(state["ema"])
        model.eval()
        out = WORK / "feat" / m["id"]
        out.mkdir(parents=True, exist_ok=True)
        data = {}
        pairs = None
        for split in ("val", "test"):
            for kind, scen in (("own", m["scenario"]), ("paired", "no_bias")):
                if kind == "paired" and (split == "val" or m["scenario"] == "no_bias"):
                    continue
                d = torch.load(one(f"{scen}_{split}.pt"), map_location="cpu", weights_only=False)
                names = list(d["filenames"])
                lat = d["latents"][:8] if SMOKE else d["latents"]
                names = names[:len(lat)]
                if pairs is None:
                    pairs = make_pairs(lat.shape[1:], N_PAIRS, 0.02, 0.98, NOISE, device)
                feat, err = features(torch, model, lat, pairs[0], pairs[1], device)
                margin = (err[:, :, 0] - err[:, :, 1]).mean(1)
                np.savez_compressed(out / f"{m['scenario']}_{split}_{kind}_noise{NOISE}_feat512.npz", feat=feat, err=err,
                                    margin=margin, filenames=np.array(names))
                data[(split, kind)] = {"names": names, "feat": feat.reshape(len(names), -1).astype(np.float64), "margin": margin.astype(np.float64),
                                       "label": np.array([int(tabs[split][f]["class_label"]) for f in names]),
                                       "bias": np.array([int(tabs[split][f]["bias_label"]) for f in names])}
        (out / "meta.json").write_text(json.dumps({**m, "run": m["run"]}))
        val, test, twin = data[("val", "own")], data[("test", "own")], data.get(("test", "paired"))
        gid = 2 * val["label"] + (val["bias"] == val["label"]).astype(int)
        heads = {"plain": (test["margin"], None if twin is None else twin["margin"], [])}
        for head, bal in (("refit", True), ("refit_unbalanced", False)):
            if SMOKE:
                break
            fit = dfr.fit_dfr(val["feat"], val["label"], gid, balanced=bal)
            if fit is None:
                rows.append({"model": m["id"], "head": head + "_skipped"})
                continue
            coef, ic, mu, sd, chosen, ng = fit
            heads[head] = (((test["feat"] - mu) / sd) @ coef + ic, None if twin is None else ((twin["feat"] - mu) / sd) @ coef + ic, chosen)
        y, b = test["label"], test["bias"]
        aligned = y == b
        for head, (mo, mt, chosen) in heads.items():
            ok = (mo > 0).astype(int) == y
            grp = [float(ok[(y == c) & (b == v)].mean()) for c in (0, 1) for v in (0, 1) if ((y == c) & (b == v)).any()]
            r = {"model": m["id"], "scenario": m["scenario"], "subset": m["subset"], "draw": m["draw"], "seed": m["seed"], "run": m["run"],
                 "head": head, "acc": 100 * ok.mean(), "gap": 100 * (ok[aligned].mean() - ok[~aligned].mean()) if (~aligned).any() else "",
                 "worst_group": 100 * min(grp), "C_chosen": json.dumps(chosen)}
            if mt is not None:
                s = b == 1
                r["twin_shift_z"] = float((mo[s] - mt[s]).mean() / np.std(mt[s])) if s.any() else ""
                r["flip"] = 100 * float(((mo[s] > 0) != (mt[s] > 0)).mean()) if s.any() else ""
            rows.append(r)
            for kind, mm in (("own", mo), ("paired", mt)):
                if mm is not None:
                    preds += [(m["scenario"], m["subset"], m["draw"], m["seed"], NOISE, head, kind, n, int(a), int(c), float(v), int(v > 0))
                              for n, a, c, v in zip(test["names"], y, b, mm)]
        log(f"gpu{wid} {m['id']} done in {time.time() - t_m:.0f}s")
        keys = sorted({k for r in rows for k in r})
        with open(WORK / f"refit_1b_w{wid}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        with open(WORK / f"preds_1b_w{wid}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scenario", "subset", "draw", "seed", "noise", "head", "image_set", "filename", "class_label", "bias_label", "margin", "pred"])
            w.writerows(preds)


def main():
    if os.environ.get("SR_WORKER") is not None:
        return worker(int(os.environ["SR_WORKER"]), int(os.environ["SR_N"]))
    root = one("src/data/simba_files.json").parents[2]
    cd = one("models.json").parent
    if MODEL_FILTER or SMOKE:
        meta = json.load(open(cd / "models.json"))["models"]
        meta = [m for m in meta if not MODEL_FILTER or any(s in m["id"] for s in MODEL_FILTER.split(","))]
        meta = meta[:2] if SMOKE else meta
        nd = WORK / "ck"; nd.mkdir(exist_ok=True)
        for m in meta:
            os.symlink(cd / m["file"], nd / m["file"])
        os.symlink(cd / "dfr_kernel.py", nd / "dfr_kernel.py")
        (nd / "models.json").write_text(json.dumps({"models": meta}))
        cd = nd
    import torch

    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nw = max(2, ngpu)
    cfg = {"root": str(root), "ckpt_root": str(cd)}
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__)],
                              env=dict(os.environ, SR_WORKER=str(w), SR_N=str(nw), SR_CFG=json.dumps(cfg),
                                       **({"CUDA_VISIBLE_DEVICES": str(w % ngpu)} if ngpu else {}))) for w in range(nw)]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"worker failed: {codes}")
    log("DONE")


if __name__ == "__main__":
    sys.exit(main() or 0)
