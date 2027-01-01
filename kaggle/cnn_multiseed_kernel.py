"""Kaggle GPU kernel: multi-seed 3D ResNet-18 baseline on real SimBA volumes (one download, many seeds).
Protocol: PRIMARY prediction rule = best_matched_val = the epoch with the best
accuracy (ties: lower loss) on the MATCHED validation set (validation volumes subsampled to the bias-label agreement of
this cell's training set, src/data/matched_val.py, same volumes as the diffusion family). Labelled sensitivities: last
epoch, and best loss on the natural validation set. Every seed scores val and test on OWN images and on the PAIRED
no_bias images (same filenames), saving both logits. Weights of all three rules are kept as fp16 state dicts. Curves
are descriptive only. Nothing is ever selected on test or on conflicting-rich data.
Placeholders (top-level one-line `KEY = ...`; edit by hand or via scripts/launch_kaggle.py --set):
SCENARIO, SEEDS, EPOCHS, TAG, SUBSET, DRAW, SUBSET_FILENAMES, BATCH, NORMALIZE, WARMUP_EPOCHS.
PROTOCOL v2 (14 Nov, post hoc amendment logged in docs/analysis-plan.md): defaults are now BATCH=8,
NORMALIZE=True, WARMUP_EPOCHS=1 (the S2 robustness setting is the new primary CNN). The 11 and 12 Nov runs used the
published batch-2 raw-intensity protocol (v1) and stay as a labelled sensitivity; set --set BATCH=2 --set NORMALIZE=False
--set WARMUP_EPOCHS=0 to reproduce v1. Speed-only flags (no effect on the maths): cudnn.benchmark always on,
CHANNELS_LAST (channels_last_3d) set by the micro-benchmark. ACCUM=A splits a batch into A micro-batches if batch 8 does
not fit a T4. MAX_WALL_MIN (0 = off): the kernel stops cleanly (exit 0, outputs kept) before a seed or epoch that does not
fit. HF_REPO: finished seeds are pushed to this private HF dataset repo (token from the Kaggle Secret HF_TOKEN, never
logged) and restored from it on the next start. A RESULT_JSON line is printed after every seed.
Layout: the scenario train/val/test zips plus (scenario != no_bias) no_bias val/test zips as the paired images are
extracted to {DATA}/{scenario}/{split}/{id}/ and {DATA}/paired_nobias/{split}/{id}/ (image.nii.gz or image.npy, meta.json).
Outputs: outputs/cnn_<scenario><TAG>/seed<S>/{summary.json, predictions.csv, curves.json, export.json,
last_fp16.pt, best_fp16.pt, bestmatched_fp16.pt, matched_val.json}. Resumable per seed and per stage (train+export, then scoring). Smoke test on CPU:
  python kaggle/cnn_multiseed_kernel.py --smoke [--smoke-dir D] [--scenario S] [--normalize] [--warmup N] [--batch N]
"""

import argparse
import csv
import glob
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import socket
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

WORK = Path("/kaggle/working")
SCENARIO = "near_bias"  # PLACEHOLDER: near_bias | no_bias | far_bias
SEEDS = [0, 1, 2]  # PLACEHOLDER
EPOCHS = 12  # PLACEHOLDER
TAG = ""  # PLACEHOLDER: suffix for the output folder, e.g. "_r095" or "_robust"
SUBSET = "full"  # PLACEHOLDER: label written to predictions.csv / summary: full, r0.80, r0.95, n740
DRAW = 0  # PLACEHOLDER: subsample draw index of SUBSET_FILENAMES (0, 1, 2), recorded in summary.json
SUBSET_FILENAMES = None  # PLACEHOLDER: list of train filenames, or None for the full train split
BATCH = 8  # PLACEHOLDER: protocol v2 = 8 (v1 published baseline = 2)
NORMALIZE = True  # PLACEHOLDER: True = z-score each volume over nonzero voxels (v1 = False)
WARMUP_EPOCHS = 1  # PLACEHOLDER: linear lr warmup epochs (counted inside EPOCHS); v1 = 0
ACCUM = 4  # PLACEHOLDER: micro-batches per batch. MEASURED 14 Nov: batch 4 and 8 run out of memory on a 15.6 GB T4 (batch 2 peaks at 7 GB), so v2 = batch 8 as 4 micro-batches of 2 (BatchNorm still sees 2 volumes)
CHANNELS_LAST = False  # PLACEHOLDER: channels_last_3d, speed only; switched on only after the micro-benchmark
MAX_WALL_MIN = 0  # PLACEHOLDER: stop cleanly before a seed or epoch that would not fit (0 = no limit)
PARALLEL = True  # PLACEHOLDER: MEASURED 14 Nov: every session has 2 T4s whatever machine_shape says; run one seed per GPU in parallel
HF_REPO = os.environ.get("HF_REPO", "")  # PLACEHOLDER: private HF dataset repo for finished seeds ("" = off)
PROTOCOL = "v2"
# --- arms (14 Nov, pre-declared in docs/analysis-plan.md; ALL off = the v2 baseline). Every arm is reported, none is chosen
# by its test gap: tuning on test or conflicting data is forbidden. ARM is only a label (output, manifest, bootstrap).
ARM = "base"  # PLACEHOLDER: base | dropout | aug | stab | all (label only; the switches below do the work)
BALANCE = False  # PLACEHOLDER: True = group-balanced sampling over class x bias of the training rows (arm balanced, 3 Dec)
EARLY_PATIENCE = 4  # PLACEHOLDER: stop after this many epochs without a better matched-val accuracy (0 = always EPOCHS)
MIN_EPOCHS = 6  # PLACEHOLDER: never stop before this many epochs (generous: the shortcut curve is noisy)
DROPOUT = 0.0  # PLACEHOLDER: dropout before the classifier (arm dropout: 0.3)
AUG = "none"  # PLACEHOLDER: "light" = shift +-3 voxels, intensity scale, noise; no flips (arm aug)
BN_RECOMPUTE = 0  # PLACEHOLDER: EMA arms: re-estimate BatchNorm statistics on this many fixed clean TRAIN volumes before every evaluation (0 = off, old behaviour; 256 = the declared 16 Nov fix)
EMA = 0.0  # PLACEHOLDER: EMA decay of the weights, 0 = off (arm stab: 0.98 per step)
LABEL_SMOOTH = 0.0  # PLACEHOLDER: label smoothing of the training loss (arm stab: 0.1)
LR, WD, WORKERS = 1e-4, 1e-4, 4
RAW = Path("/tmp/cnn_raw")  # kept out of /kaggle/working so raw volumes are not saved as kernel output
DATA = Path("/tmp/cnn_data")
PAIRED = "paired_nobias"
RULES = ("best_matched_val", "last", "best_val_loss")  # primary first
SMOKE = False


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_one(pattern):
    """Exactly one hit or raise (E4: no silent shortest-path pick)."""
    hits = sorted(glob.glob(pattern, recursive=True))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one match for {pattern}, got {len(hits)}: {hits[:5]}")
    return Path(hits[0])


def find_code_root():
    return find_one("/kaggle/input/**/simba_files.json").parents[2]


def read_table(path):
    with open(path, newline="") as f:
        return [{"filename": r["filename"], "class_label": int(r["class_label"]), "bias_label": int(r["bias_label"])}
                for r in csv.DictReader(f)]


def download(url, dest, expected_bytes):
    socket.setdefaulttimeout(120)  # a stalled connection raises instead of hanging for hours
    for attempt in range(1, 4):
        try:
            urllib.request.urlretrieve(url, dest)
            if dest.stat().st_size >= 0.99 * expected_bytes:
                log(f"downloaded {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)")
                return
            log(f"{dest.name} short after attempt {attempt}")
        except Exception as exc:  # network errors are retried
            log(f"download attempt {attempt} failed for {dest.name}: {exc}")
    raise SystemExit(f"could not download {dest.name}")


def fake_zip(scen, split, dest, table, shape=(32, 32, 32)):
    """Smoke only: a zip of tiny integer-valued nii.gz volumes named like the real ones (same names across scenarios)."""
    import nibabel as nib

    rng = np.random.default_rng(abs(hash((scen, split))) % 2**32)
    with zipfile.ZipFile(dest, "w") as zf:
        for row in table:
            v = np.zeros(shape, np.int16)
            v[4:-4, 4:-4, 4:-4] = np.rint(rng.random([s - 8 for s in shape]) * 800 + 20 * row["class_label"])
            p = dest.parent / "tmp_vol.nii.gz"
            nib.save(nib.Nifti1Image(v, np.eye(4)), str(p))
            zf.write(p, f"{scen}_{split}/{row['filename']}")
            p.unlink()


def build_split(scen, split, cell, table, zip_path, cache=True):
    """Extract one zip, lay it out in the SimBADataset format, write the lossless .npy cache. Returns n subjects."""
    from src.data.dataset import cache_npy

    split_dir = DATA / cell / split
    if (split_dir / ".complete").exists() and len([d for d in split_dir.iterdir() if d.is_dir()]) == len(table):
        log(f"{cell} {split}: already laid out")
        return len(table)
    shutil.rmtree(split_dir, ignore_errors=True)
    extract_dir = RAW / f"{scen}_{split}"
    shutil.rmtree(extract_dir, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    found = {}
    for p in extract_dir.rglob("*.nii.gz"):
        if p.name in found:
            raise SystemExit(f"duplicate filename {p.name} in {zip_path.name}")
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
    if cache:  # int16 .npy is 5x larger than the .nii.gz: the nii.gz is dropped once cached (disk), paired sets stay gz
        n = cache_npy(str(split_dir), workers=4)
        if n != len(table):
            raise SystemExit(f"{cell} {split}: cached {n} volumes, expected {len(table)}")
        for d in split_dir.iterdir():
            if d.is_dir() and (d / "image.npy").exists():
                (d / "image.nii.gz").unlink(missing_ok=True)
    (split_dir / ".complete").write_text("ok")
    log(f"{cell} {split}: {len(table)} subjects laid out, .npy cache built")
    return len(table)


def laid_filenames(cell, split):
    d = DATA / cell / split
    return [json.loads((s / "meta.json").read_text())["filename"] for s in sorted(p for p in d.iterdir() if p.is_dir())]


def md5_names(names):
    return hashlib.md5("\n".join(sorted(names)).encode()).hexdigest()


def layout(root, tables, manifest):
    """Download (or synthesise in smoke) and lay out own and paired splits. Returns (n_train, md5 of train names)."""
    RAW.mkdir(parents=True, exist_ok=True)
    log(f"free disk under {RAW.parent}: {shutil.disk_usage(RAW.parent).free / 1e9:.1f} GB")
    jobs = [(SCENARIO, s, SCENARIO) for s in ("train", "val", "test")]
    if SCENARIO != "no_bias":  # paired images: the same subjects (same filenames) without the bias
        jobs += [("no_bias", s, PAIRED) for s in ("val", "test")]
    for scen, split, cell in jobs:
        table = tables[split]
        if scen == SCENARIO and split == "train" and SUBSET_FILENAMES is not None:
            want = set(SUBSET_FILENAMES)
            table = [r for r in table if r["filename"] in want]
            log(f"train subset: {len(table)} rows kept")
            if len(table) != len(SUBSET_FILENAMES) or len(want) != len(SUBSET_FILENAMES):
                raise SystemExit(f"subset mismatch: {len(table)} rows in train.csv vs {len(SUBSET_FILENAMES)} requested")
        name = f"{scen}_{split}.zip"
        zpath = RAW / name
        if (DATA / cell / split / ".complete").exists():
            pass
        elif SMOKE:
            fake_zip(scen, split, zpath, table)
        else:
            download(manifest["api"] + str(manifest["zips"][name]["id"]), zpath, manifest["zips"][name]["bytes"])
        for attempt in range(1, 4):
            try:
                build_split(scen, split, cell, table, zpath, cache=cell != PAIRED)
                break
            except zipfile.BadZipFile:
                log(f"{name}: corrupt zip (attempt {attempt}), downloading again")
                zpath.unlink(missing_ok=True)
                if SMOKE or attempt == 3:
                    raise
                download(manifest["api"] + str(manifest["zips"][name]["id"]), zpath, manifest["zips"][name]["bytes"])
        if sorted(laid_filenames(cell, split)) != sorted(r["filename"] for r in table):
            raise SystemExit(f"{cell} {split}: laid out filenames differ from the CSV")
    names = laid_filenames(SCENARIO, "train")
    if SUBSET_FILENAMES is not None:
        assert len(names) == len(SUBSET_FILENAMES) and set(names) == set(SUBSET_FILENAMES)
    if SCENARIO != "no_bias":  # fail now, not after hours of training: paired sets must match the own sets subject by subject
        for split in ("val", "test"):
            if laid_filenames(SCENARIO, split) != laid_filenames(PAIRED, split):
                raise SystemExit(f"paired {split} set differs from the own {split} set (names or order)")
    return len(names), md5_names(names)


def versions():
    out = {"python": platform.python_version()}
    for m in ("torch", "numpy", "monai", "nibabel"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = "not-importable"
    import torch

    out["cuda"] = torch.version.cuda
    out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    out["gpu_count"] = torch.cuda.device_count()
    try:
        out["nvidia_smi"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        out["nvidia_smi"] = "unavailable"
    return out


def load_model(weights, device):
    import torch
    from src.models.resnet import build_resnet18

    state = torch.load(weights, map_location="cpu", weights_only=False)
    model = build_resnet18(in_ch=1, n_classes=2, dropout=DROPOUT)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state["model"].items()})
    model = model.to(device).eval()
    if CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last_3d)
    return model, state


def score_models(models, device, cell, split, amp=True, limit=None):
    """Logits of several models in ONE pass over a laid-out split (each volume is decoded once).
    models: {key: model}. amp=True scores under fp16 autocast like the training evals. Returns {key: result dict}."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from src.data.dataset import SimBADataset
    from src.training.train_cnn import prep

    ds = SimBADataset(str(DATA), cell, split, normalize=NORMALIZE, with_filename=True, classifier_only=True)
    if limit is not None:
        ds = Subset(ds, list(range(min(limit, len(ds)))))
    fn, lab, bias = [], [], []
    lg = {k: [] for k in models}
    use_amp = amp and device.type == "cuda"
    t0 = time.time()
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=max(1, BATCH // max(1, ACCUM)), shuffle=False, num_workers=WORKERS,
                            pin_memory=device.type == "cuda"):  # micro-batch size: batch 8 runs a T4 out of memory
            x = prep(b["image"], device, CHANNELS_LAST)
            for k, m in models.items():
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    lg[k].append(m(x).float().cpu().numpy())
            fn += list(b["filename"]); lab += b["label"].tolist(); bias += b["bias_label"].tolist()
    log(f"scored {cell}/{split}: {len(fn)} volumes x {len(models)} models in {time.time() - t0:.0f}s")
    return {k: {"filename": fn, "label": np.array(lab), "bias": np.array(bias),
                "logits": np.concatenate(v).astype(np.float32)} for k, v in lg.items()}


def export_fp16(state, dst, rule):
    import torch

    sd = {k: (v.half() if v.is_floating_point() and not k.endswith(("running_mean", "running_var")) else v).cpu()
          for k, v in state["model"].items()}  # BN running stats stay fp32 (variance can exceed the fp16 range)
    for k, v in sd.items():
        if v.is_floating_point() and not bool(torch.isfinite(v.float()).all()):
            raise SystemExit(f"non-finite value in {k} after fp16 export")
    tmp = dst.parent / (dst.name + ".tmp")
    torch.save({"model": sd, "epoch": int(state["epoch"]), "rule": rule}, tmp)
    os.replace(tmp, dst)


def matched_names(tables, train_names):
    """Matched validation subset (S1): val volumes subsampled to the label-bias agreement of this train set."""
    from src.data.matched_val import agreement, matched_val_names

    tr = {r["filename"]: r for r in tables["train"]}
    a = agreement([tr[n]["class_label"] for n in train_names], [tr[n]["bias_label"] for n in train_names])
    v = tables["val"]
    return a, matched_val_names([r["filename"] for r in v], [r["class_label"] for r in v], [r["bias_label"] for r in v], a)


def stage_train(seed, out, device, matched):
    """Train (resumable via train_cnn checkpoints), write curves.json and the two fp16 weight files, export.json."""
    import torch
    from src.training.train_cnn import train_cnn

    if (out / "export.json").exists():
        log(f"seed {seed}: train+export done, skipped")
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "matched_val.json").write_text(json.dumps(matched))
    log(f"seed {seed}: arm {ARM}: dropout {DROPOUT} aug {AUG} ema {EMA} label_smooth {LABEL_SMOOTH} balance {BALANCE} early_stop patience "
        f"{EARLY_PATIENCE} min_epochs {MIN_EPOCHS}")
    log(f"seed {seed}: training up to {EPOCHS} epochs (batch {BATCH}x{ACCUM} accum, normalize {NORMALIZE}, warmup {WARMUP_EPOCHS}, "
        f"channels_last {CHANNELS_LAST})")
    deadline = None
    if MAX_WALL_MIN:  # keep 15 minutes for export, scoring and the push after the last epoch
        from src.utils import persist
        deadline = persist._START + MAX_WALL_MIN * 60 - 900
    best = Path(train_cnn(SCENARIO, str(DATA), str(out / "train"), seed=seed, epochs=EPOCHS, batch_size=BATCH, lr=LR,
                          weight_decay=WD, num_workers=WORKERS, normalize=NORMALIZE, warmup_epochs=WARMUP_EPOCHS,
                          track_split=None, select_names=set(matched), accum_steps=ACCUM,
                          channels_last=CHANNELS_LAST, deadline=deadline, dropout=DROPOUT, aug=AUG, ema_decay=EMA, bn_recompute=BN_RECOMPUTE,
                          label_smoothing=LABEL_SMOOTH, patience=EARLY_PATIENCE, min_epochs=MIN_EPOCHS, balance=BALANCE))
    bestm = out / "train" / f"{SCENARIO}_cnn_bestmatched.pt"
    from src.training.train_cnn import _latest_ckpt

    found = _latest_ckpt(out / "train", SCENARIO)
    last_ep = EPOCHS - 1 if found is None else found[0]  # early stopping: the last epoch actually trained
    last = out / "train" / f"{SCENARIO}_cnn_ckpt_{last_ep}.pt"
    if not last.exists() or not best.exists() or not bestm.exists():
        raise SystemExit(f"seed {seed}: missing last or best checkpoint under {out / 'train'}")
    last_state = torch.load(last, map_location="cpu", weights_only=False)
    best_state = torch.load(best, map_location="cpu", weights_only=False)
    bm_state = torch.load(bestm, map_location="cpu", weights_only=False)
    hist = last_state["history"]
    assert len(hist) == last_ep + 1 and last_state["epoch"] == last_ep, (len(hist), last_ep)
    (out / "curves.json").write_text(json.dumps({
        "descriptive_only": True, "note": "never used for selection; test columns are for description",
        "best_val_loss_epoch": int(best_state["epoch"]), "best_matched_val_epoch": int(bm_state["epoch"]),
        "last_epoch": last_ep, "epochs_trained": last_ep + 1, "history": hist}, indent=1))
    export_fp16(last_state, out / "last_fp16.pt", "last")
    export_fp16(best_state, out / "best_fp16.pt", "best_val_loss")
    export_fp16(bm_state, out / "bestmatched_fp16.pt", "best_matched_val")
    # fp16 export check on the first 64 val volumes (own images), fp32 compute: fp32 checkpoint vs the saved fp16 weights
    chk = {}
    for rule, ck, fp in (("last", last, out / "last_fp16.pt"), ("best_val_loss", best, out / "best_fp16.pt"),
                         ("best_matched_val", bestm, out / "bestmatched_fp16.pt")):
        m32, _ = load_model(ck, device)
        m16, _ = load_model(fp, device)
        r = score_models({"fp32": m32, "fp16": m16}, device, SCENARIO, "val", amp=False, limit=64)
        del m32, m16
        a_, b_ = r["fp32"], r["fp16"]
        chk[rule] = {"val_argmax_agreement": float((a_["logits"].argmax(1) == b_["logits"].argmax(1)).mean()),
                     "val_max_abs_logit_diff": float(np.abs(a_["logits"] - b_["logits"]).max()), "n": 64}
    (out / "export.json").write_text(json.dumps({
        "last_epoch": last_ep, "best_val_loss_epoch": int(best_state["epoch"]),
        "best_matched_val_epoch": int(bm_state["epoch"]), "fp16_vs_fp32": chk}, indent=1))
    shutil.rmtree(out / "train", ignore_errors=True)  # fp16 weights of both rules are kept; intermediates are not
    gc.collect()


def acc_block(d):
    ok = d["logits"].argmax(1) == d["label"]
    al = d["bias"] == d["label"]
    r = {"n": int(len(ok)), "acc_all": float(ok.mean()), "n_aligned": int(al.sum()), "n_conflicting": int((~al).sum())}
    r["acc_aligned"] = float(ok[al].mean()) if al.any() else None
    r["acc_conflicting"] = float(ok[~al].mean()) if (~al).any() else None
    r["gap_aligned_minus_conflicting"] = None if r["acc_aligned"] is None or r["acc_conflicting"] is None \
        else r["acc_aligned"] - r["acc_conflicting"]
    return r


def proto_label():
    """Protocol label used by the manifest and the bootstrap: arms never merge with the v2 baseline."""
    return PROTOCOL if ARM == "base" else f"{PROTOCOL}-{ARM}"


def config_dict():
    return {"PROTOCOL": proto_label(), "ARM": ARM, "EARLY_PATIENCE": EARLY_PATIENCE, "MIN_EPOCHS": MIN_EPOCHS,
            "DROPOUT": DROPOUT, "AUG": AUG, "EMA": EMA, "BN_RECOMPUTE": BN_RECOMPUTE, "LABEL_SMOOTH": LABEL_SMOOTH, "SCENARIO": SCENARIO, "SUBSET": SUBSET, "DRAW": DRAW, "EPOCHS": EPOCHS, "BATCH": BATCH,
            "ACCUM": ACCUM, "NORMALIZE": NORMALIZE, "WARMUP_EPOCHS": WARMUP_EPOCHS, "LR": LR, "WEIGHT_DECAY": WD,
            **({"BALANCE": True} if BALANCE else {})}


def cfg_id():
    from src.utils.persist import config_id
    return config_id(config_dict())


def hf_path(seed):
    return f"cnn_{SCENARIO}{TAG}_{cfg_id()}/seed{seed}"


def stage_score(seed, out, device, n_train, train_md5, vers, t0, mv):
    """Score the three rules on val and test, own and paired images (each volume decoded once, all models in one pass);
    write predictions.csv then summary.json."""
    if (out / "summary.json").exists():
        log(f"seed {seed}: summary exists, skipped")
        return
    exp = json.loads((out / "export.json").read_text())
    sets = [(s, "own", SCENARIO) for s in ("val", "test")]
    if SCENARIO != "no_bias":
        sets += [(s, "paired_nobias", PAIRED) for s in ("val", "test")]
    subset = SUBSET
    cols = ["scenario", "subset", "draw", "train_seed", "epoch_rule", "epoch", "split", "image_set", "filename",
            "class_label", "bias_label", "logit_c0", "logit_c1", "pred"]
    rules = (("best_matched_val", "bestmatched_fp16.pt", exp["best_matched_val_epoch"]),
             ("last", "last_fp16.pt", exp["last_epoch"]),
             ("best_val_loss", "best_fp16.pt", exp["best_val_loss_epoch"]))
    models, rule_key = {}, {}
    for rule, wfile, ep in rules:  # two rules that picked the same epoch have identical weights: load and score once
        if ep not in models:
            models[ep], _ = load_model(out / wfile, device)
        rule_key[rule] = ep
    log(f"seed {seed}: scoring {len(models)} distinct models (epochs {sorted(models)}) on {len(sets)} sets")
    tmp = out / "predictions.csv.tmp"
    results, own = {}, {}
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for split, iset, cell in sets:
            res = score_models(models, device, cell, split)
            for rule, wfile, ep in rules:
                d = res[ep]
                if iset == "own":
                    own[(rule, split)] = d
                else:  # paired scoring must cover exactly the same subjects, with the same labels
                    o = own[(rule, split)]
                    assert d["filename"] == o["filename"] and (d["label"] == o["label"]).all() and (d["bias"] == o["bias"]).all()
                results[f"{rule}/{split}/{iset}"] = acc_block(d)
                for i, fn in enumerate(d["filename"]):
                    l0, l1 = d["logits"][i]
                    w.writerow([SCENARIO, subset, DRAW, seed, rule, ep, split, iset, fn, int(d["label"][i]), int(d["bias"][i]),
                                f"{l0:.9g}", f"{l1:.9g}", int(l1 > l0)])
            del res
            gc.collect()
    os.replace(tmp, out / "predictions.csv")
    summary = {
        "scenario": SCENARIO, "subset": subset, "draw": DRAW, "model": "resnet18_3d", "train_seed": seed, "primary_rule": "best_matched_val",
        "rules": {"best_matched_val": {"epoch": exp["best_matched_val_epoch"], "role": "primary (S1)"},
                  "last": {"epoch": exp["last_epoch"], "role": "sensitivity"},
                  "best_val_loss": {"epoch": exp["best_val_loss_epoch"], "role": "sensitivity (natural val)"}},
        "matched_val": mv,
        "n_train": n_train, "train_filenames_md5": train_md5,
        "subset_requested_n": None if SUBSET_FILENAMES is None else len(SUBSET_FILENAMES),
        "config": {**config_dict(), "cfg_id": cfg_id(), "optimizer": "AdamW", "schedule": "cosine per epoch",
                   "amp_train": "cuda only", "channels_last": CHANNELS_LAST,
                   "scoring_precision": "fp16 autocast from the saved fp16 weights (v1 scored fp32)",
                   "TAG": TAG, "smoke": SMOKE},
        "versions": vers, "fp16_vs_fp32": exp["fp16_vs_fp32"], "results": results,
        "seconds_scoring_and_after": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps({k: v for k, v in results.items() if k.endswith("/test/own") or k.endswith("/test/paired_nobias")}, indent=1))


def result_for_log(seed, out):
    sm = json.loads((out / "summary.json").read_text())
    rec = {"seed": seed, "cfg": sm["config"]["cfg_id"], "scenario": SCENARIO, "subset": SUBSET, "draw": DRAW}
    for rule in RULES:
        o = sm["results"].get(f"{rule}/test/own")
        pr = sm["results"].get(f"{rule}/test/paired_nobias")
        rec[rule] = {"epoch": sm["rules"][rule]["epoch"], "acc": o["acc_all"], "gap": o["gap_aligned_minus_conflicting"],
                     "paired_gap": None if pr is None else pr["gap_aligned_minus_conflicting"]}
    return rec


def run_parallel(todo, ngpu):
    """One child process per GPU, each taking a share of the seeds (the data is already laid out and cached, so a child
    only trains and scores). Children print to the same live log and push their own seeds."""
    from src.utils import persist

    groups = [[s for i, s in enumerate(todo) if i % ngpu == g] for g in range(ngpu)]
    procs = []
    for g, grp in enumerate(groups):
        if not grp:
            continue
        env = {**os.environ, "CNN_WORKER": "1", "CNN_SEEDS": ",".join(map(str, grp)), "CUDA_VISIBLE_DEVICES": str(g),
               "CNN_T0": str(persist._START)}
        log(f"parallel: GPU {g} takes seeds {grp}")
        procs.append((g, subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env=env)))
    rcs = [(g, p.wait()) for g, p in procs]
    log(f"parallel workers finished: {rcs}")
    return max(rc for _, rc in rcs)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation, set before CUDA starts
    import torch
    global SEEDS
    if os.environ.get("CNN_SEEDS"):  # child process of run_parallel
        SEEDS = [int(x) for x in os.environ["CNN_SEEDS"].split(",")]

    if (SUBSET == "full") != (SUBSET_FILENAMES is None):
        raise SystemExit(f"SUBSET={SUBSET!r} inconsistent with SUBSET_FILENAMES {'unset' if SUBSET_FILENAMES is None else 'set'}")
    if not SMOKE:
        if not os.environ.get("CNN_WORKER"):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel"], check=True)
        root = find_code_root()
        manifest = json.loads((root / "src" / "data" / "simba_files.json").read_text())
        tables = {s: read_table(root / "src" / "data" / "splits" / f"{s}.csv") for s in ("train", "val", "test")}
    else:
        root = Path(__file__).resolve().parents[1]
        manifest = None
        tables = {s: [{"filename": f"subj_{s}_{i}.nii.gz", "class_label": i % 2, "bias_label": (i // 2) % 2}
                      for i in range(8)] for s in ("train", "val", "test")}
    sys.path.insert(0, str(root))
    from src.utils import persist

    if os.environ.get("CNN_T0"):  # child: the wall clock started in the parent
        persist._START = float(os.environ["CNN_T0"])
    vers = versions()
    log(f"environment: {json.dumps(vers)}")
    log(f"config {cfg_id()}: {json.dumps(config_dict())}  MAX_WALL_MIN={MAX_WALL_MIN} HF_REPO={'set' if HF_REPO else 'off'}")
    base = WORK / "outputs" / f"cnn_{SCENARIO}{TAG}"
    if not SMOKE:  # a killed earlier run may have left finished seeds on HF or in an attached dataset
        for s_ in SEEDS:
            ok = persist.restore_dir(HF_REPO, hf_path(s_), base / f"seed{s_}", marker="summary.json",
                                     attached_glob=f"/kaggle/input/**/cnn_{SCENARIO}{TAG}/seed{s_}/summary.json")
            if ok:
                got = json.loads((base / f"seed{s_}" / "summary.json").read_text()).get("config", {}).get("cfg_id")
                if got != cfg_id():
                    log(f"seed {s_}: restored summary has config {got}, expected {cfg_id()}: discarded")
                    shutil.rmtree(base / f"seed{s_}", ignore_errors=True)
    todo = [s for s in SEEDS if not (base / f"seed{s}" / "summary.json").exists()]
    if not todo:
        log("all seeds already have a summary")
        return 0
    n_train, train_md5 = layout(root, tables, manifest)
    log(f"n_train {n_train} md5 {train_md5}")
    tnames = laid_filenames(SCENARIO, "train")
    agree, mnames = matched_names(tables, tnames)
    mv = {"train_agreement": agree, "n_val_matched": len(mnames), "n_val": len(tables["val"]), "seed": 0,
          "names_md5": md5_names(mnames)}
    log(f"matched val: {json.dumps(mv)}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True  # fixed input shape: speed only
    ngpu = int(os.environ.get("CNN_FORCE_GPUS", torch.cuda.device_count() if torch.cuda.is_available() else 0))
    if PARALLEL and ngpu >= 2 and len(todo) >= 2 and not os.environ.get("CNN_WORKER"):
        return run_parallel(todo, ngpu)
    seed_min = None
    for seed in todo:
        if seed_min is not None and not persist.wall_ok(MAX_WALL_MIN, 1.15 * seed_min):
            log(f"seed {seed}: does not fit MAX_WALL_MIN={MAX_WALL_MIN} (elapsed {persist.elapsed_min():.0f} min, a seed takes about "
                f"{seed_min:.0f}); stopping cleanly, finished seeds are kept")
            break
        t0 = time.time()
        out = base / f"seed{seed}"
        try:
            stage_train(seed, out, device, mnames)
        except persist.WallClockStop as exc:
            log(f"seed {seed}: {exc}. Checkpoints kept in {out / 'train'}; exiting 0")
            persist.result_line("cnn_stopped_wall_clock", {"seed": seed, "cfg": cfg_id(), "elapsed_min": round(persist.elapsed_min(), 1)})
            return 0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        stage_score(seed, out, device, n_train, train_md5, vers, t0, mv)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        seed_min = (time.time() - t0) / 60
        persist.result_line("cnn_seed_done", {**result_for_log(seed, out), "minutes": round(seed_min, 1)})
        if not SMOKE:
            persist.push_dir(out, HF_REPO, hf_path(seed), note=f"{SCENARIO}{TAG} seed {seed} cfg {cfg_id()}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-dir", default=str(Path(__file__).resolve().parents[1] / "data" / "smoke_cnn_ms"))
    ap.add_argument("--scenario", default=SCENARIO)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--seeds", default="0", help="smoke only: comma separated training seeds")
    a = ap.parse_args()
    if a.smoke:
        import torch

        torch.set_num_threads(3)
        SMOKE, SCENARIO, SEEDS, EPOCHS, TAG = True, a.scenario, [int(x) for x in a.seeds.split(",")], 2, "_smoke"
        NORMALIZE, WARMUP_EPOCHS, BATCH, WORKERS, ACCUM = a.normalize, a.warmup, a.batch, 2, a.accum
        sd = Path(a.smoke_dir)
        WORK, RAW, DATA = sd / "work", sd / "raw", sd / "data"
        for p in (WORK, RAW, DATA):
            p.mkdir(parents=True, exist_ok=True)
    raise SystemExit(main())
