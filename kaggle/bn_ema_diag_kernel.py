"""Kaggle CPU kernel (no GPU quota): does recomputing the BatchNorm statistics fix the EMA checkpoints of CNN arm `all`?

Why (15 Nov): arm `all` seeds 2 and 3 predicted one class on validation at every epoch while their train loss fell.
`src/training/train_cnn.py:_ema_update` averages the weights but COPIES the BatchNorm running statistics from the live
model, so the exported EMA weights come with statistics that belong to other weights. This diagnostic keeps every weight
and replaces only the BatchNorm running mean and variance by statistics computed with the EMA weights on TRAIN volumes
(clean images, batch 2 like training, cumulative average). Then it scores the natural and the matched validation set.
VALIDATION ONLY: no test or counterfactual data is touched, nothing is selected or tuned here. Seeds 0 and 1 (which did
learn) are the positive control: their numbers should not get worse. If seeds 2 and 3 jump clearly above 50% the cause is
confirmed and the fix (EMA the buffers, or recompute them before every evaluation) goes into train_cnn.py.

Inputs: code dataset (beyond-pixels-code-v2) and the two PRO kernel outputs that hold the `all` weights
(cnn2all-near-r095-d0-s01 and -s23). Placeholders (one-line `KEY = ...`): SEEDS, SUBSET_FILENAMES, DROPOUT, WEIGHTS,
MAX_WALL_MIN. Output: outputs/bn_diag/seed<S>.json and bn_diag_summary.json.
"""

import csv
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
import hashlib
from pathlib import Path

import numpy as np

SEEDS = [0, 1, 2, 3]  # PLACEHOLDER
SUBSET_FILENAMES = None  # PLACEHOLDER: the 738 train filenames of near_bias r0.95 draw 0 (list)
DROPOUT = 0.3  # PLACEHOLDER: arm all
WEIGHTS = "last_fp16.pt"  # PLACEHOLDER: which exported weight file of each seed (last epoch EMA weights)
MAX_WALL_MIN = 400  # PLACEHOLDER: stop cleanly between seeds
SCENARIO = "near_bias"
WORK = Path("/kaggle/working")
RAW = Path("/tmp/cnn_raw")
DATA = Path("/tmp/cnn_data")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one match for {pattern}, got {len(hits)}: {hits[:5]}")
    return Path(hits[0])


def read_table(path):
    with open(path, newline="") as f:
        return [{"filename": r["filename"], "class_label": int(r["class_label"]), "bias_label": int(r["bias_label"])}
                for r in csv.DictReader(f)]


def download(url, dest, expected_bytes):
    socket.setdefaulttimeout(120)
    for attempt in range(1, 4):
        try:
            urllib.request.urlretrieve(url, dest)
            if dest.stat().st_size >= 0.99 * expected_bytes:
                log(f"downloaded {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)")
                return
            log(f"{dest.name} short after attempt {attempt}")
        except Exception as exc:
            log(f"download attempt {attempt} failed for {dest.name}: {exc}")
    raise SystemExit(f"could not download {dest.name}")


def build_split(scen, split, cell, table, zip_path):
    """Extract one zip, lay it out in the SimBADataset format, write the lossless .npy cache."""
    from src.data.dataset import cache_npy

    split_dir = DATA / cell / split
    if (split_dir / ".complete").exists():
        return len(table)
    shutil.rmtree(split_dir, ignore_errors=True)
    extract_dir = RAW / f"{scen}_{split}"
    shutil.rmtree(extract_dir, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    found = {}
    for p in extract_dir.rglob("*.nii.gz"):
        found[p.name] = p
    missing = [r["filename"] for r in table if r["filename"] not in found]
    if missing:
        raise SystemExit(f"{len(missing)} CSV filenames missing from {zip_path.name}, e.g. {missing[0]}")
    for i, row in enumerate(table):
        d = split_dir / f"{i:05d}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.move(str(found[row["filename"]]), str(d / "image.nii.gz"))
        (d / "meta.json").write_text(json.dumps({
            "label": row["class_label"], "bias_label": row["bias_label"], "filename": row["filename"]}))
    shutil.rmtree(extract_dir, ignore_errors=True)
    zip_path.unlink(missing_ok=True)
    n = cache_npy(str(split_dir), workers=4)
    if n != len(table):
        raise SystemExit(f"{cell} {split}: cached {n} volumes, expected {len(table)}")
    for d in split_dir.iterdir():
        if d.is_dir() and (d / "image.npy").exists():
            (d / "image.nii.gz").unlink(missing_ok=True)
    (split_dir / ".complete").write_text("ok")
    log(f"{cell} {split}: {len(table)} subjects laid out")
    return len(table)


def laid_filenames(cell, split):
    d = DATA / cell / split
    return [json.loads((s / "meta.json").read_text())["filename"] for s in sorted(p for p in d.iterdir() if p.is_dir())]


def md5_names(names):
    return hashlib.md5("\n".join(sorted(names)).encode()).hexdigest()


def layout(tables, manifest):
    RAW.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        table = tables[split]
        if split == "train" and SUBSET_FILENAMES is not None:
            want = set(SUBSET_FILENAMES)
            table = [r for r in table if r["filename"] in want]
            if len(table) != len(SUBSET_FILENAMES):
                raise SystemExit(f"subset mismatch: {len(table)} rows vs {len(SUBSET_FILENAMES)} requested")
        name = f"{SCENARIO}_{split}.zip"
        zpath = RAW / name
        if not (DATA / SCENARIO / split / ".complete").exists():
            download(manifest["api"] + str(manifest["zips"][name]["id"]), zpath, manifest["zips"][name]["bytes"])
        build_split(SCENARIO, split, SCENARIO, table, zpath)
        if sorted(laid_filenames(SCENARIO, split)) != sorted(r["filename"] for r in table):
            raise SystemExit(f"{split}: laid out filenames differ from the CSV")


def matched_names(tables, train_names):
    from src.data.matched_val import agreement, matched_val_names

    tr = {r["filename"]: r for r in tables["train"]}
    a = agreement([tr[n]["class_label"] for n in train_names], [tr[n]["bias_label"] for n in train_names])
    v = tables["val"]
    return a, matched_val_names([r["filename"] for r in v], [r["class_label"] for r in v], [r["bias_label"] for r in v], a)


def load_model(path):
    import torch
    from src.models.resnet import build_resnet18

    state = torch.load(path, map_location="cpu", weights_only=False)
    model = build_resnet18(in_ch=1, n_classes=2, dropout=DROPOUT)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state["model"].items()})
    return model.eval(), state


def loader(split):
    from torch.utils.data import DataLoader
    from src.data.dataset import SimBADataset

    ds = SimBADataset(str(DATA), SCENARIO, split, normalize=True, with_filename=True, classifier_only=True)
    return DataLoader(ds, batch_size=2, shuffle=False, num_workers=2)


def score(model, dl, matched):
    """Validation accuracy (all, matched, aligned, conflicting) and how many volumes are predicted as class 1."""
    import torch

    model.eval()
    fn, y, b, lg = [], [], [], []
    with torch.no_grad():
        for batch in dl:
            lg.append(model(batch["image"].float()).float().numpy())
            fn += list(batch["filename"]); y += batch["label"].tolist(); b += batch["bias_label"].tolist()
    lg = np.concatenate(lg); y = np.array(y); b = np.array(b)
    pred = lg.argmax(1)
    ok = pred == y
    m = np.array([f in matched for f in fn])
    al = b == y
    margin = lg[:, 1] - lg[:, 0]
    return {"acc_all": float(ok.mean()), "acc_matched": float(ok[m].mean()), "acc_aligned": float(ok[al].mean()),
            "acc_conflicting": float(ok[~al].mean()), "frac_pred_class1": float(pred.mean()),
            "margin_mean": float(margin.mean()), "margin_std": float(margin.std()), "n": int(len(y))}


def recompute_bn(model, dl):
    """Replace BN running statistics by cumulative statistics of this (EMA-weight) model on train volumes; weights untouched."""
    import torch
    import torch.nn as nn

    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all batches
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    n = 0
    with torch.no_grad():
        for batch in dl:
            if batch["image"].shape[0] < 2:
                continue  # a batch of 1 breaks BatchNorm; training skipped it too
            model(batch["image"].float()); n += batch["image"].shape[0]
    model.eval()
    return len(bns), n


def main():
    import torch

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel"], check=True)
    root = find_one("/kaggle/input/**/simba_files.json").parents[2]
    sys.path.insert(0, str(root))
    manifest = json.loads((root / "src" / "data" / "simba_files.json").read_text())
    tables = {s: read_table(root / "src" / "data" / "splits" / f"{s}.csv") for s in ("train", "val")}
    torch.set_num_threads(os.cpu_count() or 4)
    log(f"cpus {os.cpu_count()} torch {torch.__version__} threads {torch.get_num_threads()}")
    layout(tables, manifest)
    tnames = laid_filenames(SCENARIO, "train")
    agree, mnames = matched_names(tables, tnames)
    mset = set(mnames)
    log(f"train n {len(tnames)} agreement {agree:.3f} matched val {len(mnames)}")
    out = WORK / "outputs" / "bn_diag"
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    summary = {}
    for seed in SEEDS:
        if (time.time() - t_start) / 60 > MAX_WALL_MIN:
            log("wall limit reached, stopping cleanly")
            break
        t0 = time.time()
        path = find_one(f"/kaggle/input/**/cnn_near_bias_v2all_r095_d0/seed{seed}/{WEIGHTS}")
        model, state = load_model(path)
        res = {"seed": seed, "weights": str(path), "epoch": int(state.get("epoch", -1))}
        val = loader("val")
        res["orig_buffers"] = score(model, val, mset)
        log(f"seed {seed} epoch {res['epoch']} ORIGINAL buffers: {json.dumps(res['orig_buffers'])}")
        nbn, nvol = recompute_bn(model, loader("train"))
        res["bn_layers"], res["bn_volumes"] = nbn, nvol
        res["recomputed_buffers"] = score(model, val, mset)
        log(f"seed {seed} RECOMPUTED buffers ({nbn} BN layers, {nvol} train volumes): {json.dumps(res['recomputed_buffers'])}")
        res["minutes"] = round((time.time() - t0) / 60, 1)
        (out / f"seed{seed}.json").write_text(json.dumps(res, indent=1))
        summary[seed] = res
        print("RESULT_JSON " + json.dumps({"bn_diag": seed, "orig_acc_matched": res["orig_buffers"]["acc_matched"],
                                           "new_acc_matched": res["recomputed_buffers"]["acc_matched"]}), flush=True)
        del model
    (out / "bn_diag_summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
