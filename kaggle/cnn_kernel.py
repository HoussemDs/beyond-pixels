"""Kaggle GPU kernel: ResNet-18 CNN baseline on real SimBA volumes, scored on the same test split as the diffusion eval.

Downloads the train, val and test zips for one scenario from Borealis, lays the volumes out as
{root}/{scenario}/{split}/{id}/image.nii.gz + meta.json (label and bias_label from the split CSVs), trains with
src/training/train_cnn.py, then reports overall, aligned and conflicting accuracy on the test split.
Outputs go to /kaggle/working/outputs/cnn_<scenario>.
"""

import os as _os
if _os.environ.get("ALLOW_LEGACY") != "1":  # deprecated 14 Nov: kept for provenance of the 11 Nov pilot runs only
    raise SystemExit("DEPRECATED kernel: cnn_kernel.py. Use kaggle/cnn_multiseed_kernel.py (see docs/REPRODUCE.md). Set ALLOW_LEGACY=1 to run it anyway.")


import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

WORK = Path("/kaggle/working")
SCENARIO = os.environ.get("CNN_SCENARIO", "near_bias")
EPOCHS = int(os.environ.get("CNN_EPOCHS", "12"))
SEED = int(os.environ.get("CNN_SEED", "0"))
RAW = Path("/tmp/cnn_raw")  # kept out of /kaggle/working so raw volumes are not saved as kernel output
DATA = Path("/tmp/cnn_data")
SUBSET_FILENAMES = None  # set by the launcher to a list of train filenames for a correlation-controlled cell


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_code_root():
    hits = sorted(glob.glob("/kaggle/input/**/simba_files.json", recursive=True), key=len)
    if not hits:
        raise SystemExit("simba_files.json not found under /kaggle/input")
    return Path(hits[0]).parents[2]


def download(url, dest, expected_bytes):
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


def build_split(root, split, zip_path, table):
    """Extract one zip and lay it out in the SimBADataset format. Returns the number of subjects."""
    extract_dir = RAW / f"{SCENARIO}_{split}"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    by_name = {p.name: p for p in extract_dir.rglob("*.nii.gz")}
    names = table["filename"].tolist()
    missing = [n for n in names if n not in by_name]
    if missing:
        raise SystemExit(f"{len(missing)} CSV filenames missing from {zip_path.name}, e.g. {missing[0]}")
    split_dir = DATA / SCENARIO / split
    for i, (fname, row) in enumerate(zip(names, table.itertuples(index=False))):
        sid = f"{i:05d}"
        d = split_dir / sid
        d.mkdir(parents=True, exist_ok=True)
        shutil.move(str(by_name[fname]), str(d / "image.nii.gz"))
        (d / "meta.json").write_text(json.dumps({
            "label": int(row.class_label), "bias_label": int(row.bias_label), "filename": fname,
        }))
    shutil.rmtree(extract_dir, ignore_errors=True)
    zip_path.unlink(missing_ok=True)
    log(f"{SCENARIO} {split}: {len(names)} subjects laid out")
    return len(names)


def evaluate(root, ckpt_path):
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    from src.data.dataset import SimBADataset
    from src.models.resnet import build_resnet18

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_resnet18(in_ch=1, n_classes=2).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    ds = SimBADataset(str(DATA), SCENARIO, "test")
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=2)
    preds, labels, biases, probs, fnames = [], [], [], [], []
    with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda"):
        for batch in loader:
            logits = model(batch["image"].to(device)).float()
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            labels.extend(batch["label"].tolist())
            biases.extend(batch["bias_label"].tolist())
    for sid in ds.subjects:
        meta = json.loads((DATA / SCENARIO / "test" / sid / "meta.json").read_text())
        fnames.append(meta["filename"])
    preds, labels, biases, probs = map(np.array, (preds, labels, biases, probs))
    correct = preds == labels
    aligned = biases == labels
    conflicting = ~aligned
    # per-subject predictions, so the paired statistics can use the same subjects as the diffusion eval
    pd_out = pd.DataFrame({
        "subject_id": ds.subjects, "filename": fnames, "seed": SEED, "scenario": SCENARIO,
        "class_label": labels, "bias_label": biases, "p_disease": probs, "pred": preds,
        "correct": correct.astype(int), "aligned": aligned.astype(int),
    })
    summary = {
        "scenario": SCENARIO, "model": "resnet18_3d", "epochs": EPOCHS, "seed": SEED,
        "ckpt": str(ckpt_path), "n": int(len(labels)),
        "acc_all": float(correct.mean()),
        "acc_aligned": float(correct[aligned].mean()),
        "acc_conflicting": float(correct[conflicting].mean()),
        "n_aligned": int(aligned.sum()), "n_conflicting": int(conflicting.sum()),
    }
    summary["gap_aligned_minus_conflicting"] = summary["acc_aligned"] - summary["acc_conflicting"]
    out = WORK / "outputs" / f"cnn_{SCENARIO}"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{SCENARIO}_cnn_test_summary.json").write_text(json.dumps(summary, indent=2))
    pd_out.to_csv(out / f"{SCENARIO}_cnn_test_predictions.csv", index=False)
    log(json.dumps(summary, indent=2))


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel"], check=True)
    import pandas as pd

    root = find_code_root()
    sys.path.insert(0, str(root))
    from src.training.train_cnn import train_cnn

    manifest = json.loads((root / "src" / "data" / "simba_files.json").read_text())
    api, zips = manifest["api"], manifest["zips"]
    RAW.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        name = f"{SCENARIO}_{split}.zip"
        zpath = RAW / name
        download(api + str(zips[name]["id"]), zpath, zips[name]["bytes"])
        table = pd.read_csv(root / "src" / "data" / "splits" / f"{split}.csv")
        if split == "train" and SUBSET_FILENAMES is not None:
            # correlation-controlled training subset: keep only the listed volumes (test and val untouched)
            table = table[table["filename"].isin(set(SUBSET_FILENAMES))].reset_index(drop=True)
            log(f"train subset: {len(table)} rows kept")
        build_split(root, split, zpath, table)

    out_dir = WORK / "outputs" / f"cnn_{SCENARIO}" / "train"
    best = train_cnn(SCENARIO, str(DATA), str(out_dir), seed=SEED, epochs=EPOCHS, batch_size=2)
    log(f"best checkpoint {best}")
    evaluate(root, best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
