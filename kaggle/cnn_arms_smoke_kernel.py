"""Kaggle CPU smoke test (no GPU quota) of the CNN arms and early stopping, on synthetic 32^3 volumes.
Checks: every arm trains (baseline, dropout, light augmentation, EMA + label smoothing, all together), the checkpoints load
into a model with the matching dropout, EMA checkpoints hold the EMA weights, early stopping fires on noise labels and the
'last epoch' is found from the checkpoints, and resuming after the stop does not train further. One RESULT_JSON line per
check; the kernel exits nonzero if any check fails.
"""
import glob
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path("/tmp/arms_smoke/data")
OUT = Path("/tmp/arms_smoke_out")  # kept out of the kernel output so the download stays tiny


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def make_split(cell, split, n, seed, informative=True):
    rng = np.random.default_rng(seed)
    d = DATA / cell / split
    names = []
    for i in range(n):
        sd = d / f"{i:05d}"
        sd.mkdir(parents=True, exist_ok=True)
        y = i % 2
        v = np.zeros((32, 32, 32), np.int16)
        v[4:-4, 4:-4, 4:-4] = np.rint(rng.random((24, 24, 24)) * 700 + (60 * y if informative else 0) + 20)
        np.save(sd / "image.npy", v)
        fn = f"{split}_{i:03d}.nii.gz"
        (sd / "meta.json").write_text(json.dumps({"label": y, "bias_label": (i // 2) % 2, "filename": fn}))
        names.append(fn)
    return names


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel"], check=True)
    hits = glob.glob("/kaggle/input/**/src/training/train_cnn.py", recursive=True)
    root = Path(hits[0]).parents[2]
    sys.path.insert(0, str(root))
    import torch

    torch.set_num_threads(3)
    from src.models.resnet import build_resnet18
    from src.training.train_cnn import _latest_ckpt, train_cnn

    shutil.rmtree(DATA.parent, ignore_errors=True)
    make_split("c", "train", 16, 1)
    val_names = make_split("c", "val", 12, 2)
    sel = set(val_names[:8])
    make_split("n", "train", 16, 3, informative=False)  # noise labels: the matched-val curve cannot improve for long
    make_split("n", "val", 12, 4, informative=False)
    nsel = set(f"val_{i:03d}.nii.gz" for i in range(8))
    arms = {"base": {}, "dropout": {"dropout": 0.3}, "aug": {"aug": "light"},
            "stab": {"ema_decay": 0.9, "label_smoothing": 0.1},
            "all": {"dropout": 0.3, "aug": "light", "ema_decay": 0.9, "label_smoothing": 0.1}}
    fails = []
    for name, kw in arms.items():
        od = OUT / name
        shutil.rmtree(od, ignore_errors=True)
        t0 = time.time()
        try:
            best = train_cnn("c", str(DATA), str(od), seed=0, epochs=2, batch_size=4, accum_steps=2, normalize=True,
                             warmup_epochs=1, num_workers=0, select_names=sel, **kw)
            bm = torch.load(od / "c_cnn_bestmatched.pt", map_location="cpu", weights_only=False)
            m = build_resnet18(in_ch=1, n_classes=2, dropout=kw.get("dropout", 0.0))
            m.load_state_dict(bm["model"])  # keys must match the arm's architecture
            last = torch.load(od / "c_cnn_ckpt_1.pt", map_location="cpu", weights_only=False)
            ok = "model_train" in last
            if "ema_decay" in kw:
                same = all(torch.equal(a, b) for a, b in zip(last["model"].values(), last["model_train"].values()))
                ok = ok and not same  # the evaluated weights must be the EMA weights, not the raw ones
            fin = all(np.isfinite(h["train_loss"]) for h in last["history"])
            res = {"arm": name, "ok": bool(ok and fin), "epochs": len(last["history"]), "seconds": round(time.time() - t0, 1)}
        except Exception as exc:  # noqa: BLE001
            res = {"arm": name, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        print("RESULT_JSON arm " + json.dumps(res), flush=True)
        if not res["ok"]:
            fails.append(name)
    # early stopping on noise labels, then resume must not train further
    od = OUT / "early"
    shutil.rmtree(od, ignore_errors=True)
    train_cnn("n", str(DATA), str(od), seed=0, epochs=12, batch_size=4, accum_steps=2, normalize=True, num_workers=0,
              select_names=nsel, patience=2, min_epochs=3)
    found = _latest_ckpt(od, "n")
    stopped = found is not None and found[0] < 11
    train_cnn("n", str(DATA), str(od), seed=0, epochs=12, batch_size=4, accum_steps=2, normalize=True, num_workers=0,
              select_names=nsel, patience=2, min_epochs=3)  # resume
    found2 = _latest_ckpt(od, "n")
    ok = bool(stopped and found2[0] == found[0])
    print("RESULT_JSON early_stop " + json.dumps({"ok": ok, "last_epoch_trained": found[0], "after_resume": found2[0]}), flush=True)
    if not ok:
        fails.append("early_stop")
    print("RESULT_JSON summary " + json.dumps({"failed": fails}), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
