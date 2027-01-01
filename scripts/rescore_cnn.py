"""Rescore a saved CNN best.pt on the test volumes (CPU, streaming from the zip, nothing extracted to disk).
Usage: .venv/bin/python scripts/rescore_cnn.py --scenario near_bias --ckpt <best.pt> --train-seed 0 [--limit N] [--threads 3]
Writes <ckpt folder>/../<scenario>_cnn_test_predictions_rescored.csv (+ _summary_rescored.json) with the same columns as the Kaggle
CNN predictions.csv plus logit0, logit1. Resumable: rows already in a partial .part file are kept. Same preprocessing as training:
raw int intensities, zero pad to a multiple of 8, fp32, eval mode (no AMP). Subject order and labels from data/simba_jamia2024/test.csv.
"""
import argparse
import csv
import gzip
import io
import json
import os
import sys
import time
import zipfile

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import torch  # noqa: E402


def load_vol(zf, member):
    import nibabel as nib
    raw = gzip.decompress(zf.read(member))
    img = nib.Nifti1Image.from_bytes(raw)
    a = np.asarray(img.dataobj, dtype=np.float32)
    return np.pad(a, [(0, (-s) % 8) for s in a.shape])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default=None, help="override output csv path")
    a = ap.parse_args()
    torch.set_num_threads(min(a.threads, 3))
    from src.models.resnet import build_resnet18
    rows = list(csv.DictReader(open("data/simba_jamia2024/test.csv")))
    n = len(rows) if a.limit is None else a.limit
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(a.ckpt)), f"{a.scenario}_cnn_test_predictions_rescored.csv")
    part = out + ".part"
    done = {}
    if os.path.exists(part):
        done = {r["subject_id"]: r for r in csv.DictReader(open(part))}
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_resnet18(in_ch=1, n_classes=2)
    model.load_state_dict(st["model"])
    model.eval()
    cols = ["subject_id", "filename", "seed", "scenario", "class_label", "bias_label", "p_disease", "pred", "correct", "aligned", "logit0", "logit1"]
    zf = zipfile.ZipFile(f"data/simba_jamia2024/{a.scenario}_test.zip")
    names = {os.path.basename(i): i for i in zf.namelist() if i.endswith(".nii.gz")}
    t0 = time.time()
    with open(part, "a", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        if not done:
            w.writeheader()
        for i in range(n):
            sid = f"{i:05d}"
            if sid in done:
                continue
            r = rows[i]
            x = torch.from_numpy(load_vol(zf, names[r["filename"]]))[None, None]
            with torch.inference_mode():
                lg = model(x).float()[0]
            y, b = int(r["class_label"]), int(r["bias_label"])
            pred = int(lg.argmax())
            w.writerow(dict(subject_id=sid, filename=r["filename"], seed=a.train_seed, scenario=a.scenario, class_label=y,
                            bias_label=b, p_disease=float(torch.softmax(lg, 0)[1]), pred=pred, correct=int(pred == y),
                            aligned=int(y == b), logit0=float(lg[0]), logit1=float(lg[1])))
            fh.flush()
            print(f"{i + 1}/{n} {(time.time() - t0) / (i + 1 - len(done)):.1f}s/vol", flush=True)
    res = list(csv.DictReader(open(part)))
    if len(res) < len(rows):
        print(f"partial: {len(res)}/{len(rows)} rows kept in {part}")
        return
    os.replace(part, out)
    c = np.array([int(r["correct"]) for r in res]); al = np.array([int(r["aligned"]) for r in res]) == 1
    s = dict(scenario=a.scenario, seed=a.train_seed, ckpt=a.ckpt, ckpt_epoch=st.get("epoch"), n=len(c), acc_all=c.mean(),
             acc_aligned=c[al].mean(), acc_conflicting=c[~al].mean(), gap_aligned_minus_conflicting=c[al].mean() - c[~al].mean(),
             note="CPU fp32 eval-mode rescore of the saved best-val-loss checkpoint")
    json.dump(s, open(out.replace("predictions_rescored.csv", "summary_rescored.json"), "w"), indent=1, default=float)
    print(json.dumps(s, default=float))


if __name__ == "__main__":
    main()
