"""CPU smoke test: 64 synthetic volumes through splits, training, diffusion scoring, metrics and the prediction table."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.splits import make_splits
from src.metrics.localization import localization_metrics
from src.metrics.shortcut import bias_attribution_ratio
from src.models.latent_unet import LatentUNet3D
from src.scoring.calibration import apply_calibrator, fit_calibrator
from src.scoring.diffusion_scorer import class_scores
from src.utils.run_log import print_header

N_SUBJECTS = 64
SIZE = 16
N_SCORED = 8
CELL_ID = "smoke"
SEED = 0
CNN_STEPS = 60
N_PAIRS = 8
OUT_DIR = ROOT / "outputs" / "smoke"
PRED_COLUMNS = ["subject_id", "cell_id", "family", "seed", "split",
                "score_c0", "score_c1", "p_disease", "p_disease_nobias"]
TIME_BUDGET_S = 300.0


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 4, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(4, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(8, 2),
        )

    def forward(self, x):
        return self.net(x)


def make_volumes(rng):
    labels = rng.integers(0, 2, N_SUBJECTS)
    aligned = rng.random(N_SUBJECTS) < 0.8
    bias = np.where(aligned, labels, 1 - labels)
    mask_d = np.zeros((SIZE, SIZE, SIZE), np.uint8)
    mask_d[3:7, 3:7, 3:7] = 1
    mask_b = np.zeros((SIZE, SIZE, SIZE), np.uint8)
    mask_b[9:13, 2:6, 9:13] = 1
    vols = rng.normal(0.0, 0.1, (N_SUBJECTS, SIZE, SIZE, SIZE)).astype(np.float32)
    vols += (labels[:, None, None, None] * mask_d).astype(np.float32)
    vols += (bias[:, None, None, None] * mask_b).astype(np.float32)
    return vols, labels, bias, mask_d, mask_b


def train_classifier(model, x, y):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(SEED)
    model.train()
    loss = None
    for _ in range(CNN_STEPS):
        idx = torch.randint(0, x.shape[0], (8,), generator=gen)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss)


@torch.no_grad()
def cnn_logits(model, x):
    model.eval()
    return model(x).numpy()


def to_latents(x):
    return F.avg_pool3d(x, 2).repeat(1, 3, 1, 1, 1).numpy().astype(np.float32)


def load_split_indices(path, key):
    with open(path) as f:
        payload = json.load(f)
    return [int(s) for s in payload[key]], payload


def main(argv=None):
    t0 = time.time()
    print_header("smoke_test.py")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits_dir = OUT_DIR / "splits"

    vols, labels, bias, mask_d, mask_b = make_volumes(rng)
    split_path = make_splits(CELL_ID, SEED, N_SUBJECTS, splits_dir, labels=labels, bias_labels=bias)
    train_idx, _ = load_split_indices(split_path, "train")
    val_idx, payload = load_split_indices(split_path, "val")
    aligned_all = set(load_split_indices(split_path, "test_aligned")[0])
    test_idx = [int(s) for s in payload["test_paired"]][:N_SCORED]
    if len(set(labels[val_idx])) < 2:
        raise RuntimeError("smoke validation split has one class; change SEED")
    print(f"split: train={len(train_idx)} val={len(val_idx)} test_scored={len(test_idx)}")

    x = torch.from_numpy(vols)[:, None]
    y = torch.from_numpy(labels).long()
    clf_cnn = TinyClassifier()
    final_loss = train_classifier(clf_cnn, x[train_idx], y[train_idx])
    print(f"tiny classifier trained {CNN_STEPS} steps, final loss {final_loss:.4f}")

    x_nobias = x.clone()
    occ = torch.from_numpy(mask_b.astype(bool))
    x_nobias[:, 0] = x_nobias[:, 0].masked_fill(occ, 0.0)

    logits = cnn_logits(clf_cnn, x)
    logits_nb = cnn_logits(clf_cnn, x_nobias)

    torch.manual_seed(SEED)
    unet = LatentUNet3D(in_ch=3, base=8, num_classes=2)
    lat = torch.from_numpy(to_latents(x))
    lat_nb = torch.from_numpy(to_latents(x_nobias))

    scores_val = class_scores(unet, lat[val_idx], n_pairs=N_PAIRS, seed=SEED)
    calibrator = fit_calibrator(scores_val, labels[val_idx])
    scores_test = class_scores(unet, lat[test_idx], n_pairs=N_PAIRS, seed=SEED)
    scores_test_nb = class_scores(unet, lat_nb[test_idx], n_pairs=N_PAIRS, seed=SEED)
    p_diff = apply_calibrator(calibrator, scores_test)
    p_diff_nb = apply_calibrator(calibrator, scores_test_nb)
    print(f"diffusion scores shape {scores_test.shape}, pairs per volume {N_PAIRS}")

    rng_map = np.random.default_rng(SEED + 1)
    attr_d = mask_d.astype(float) + rng_map.normal(0.0, 0.2, mask_d.shape)
    attr_b = mask_b.astype(float) + rng_map.normal(0.0, 0.2, mask_b.shape)
    loc = localization_metrics(attr_d, mask_d)
    bar = bias_attribution_ratio(attr_b, mask_b, mask_d)
    for k, v in loc.items():
        if not np.isfinite(v):
            raise AssertionError(f"localization metric {k} is not finite on the synthetic map")
    if not np.isfinite(bar):
        raise AssertionError("bias attribution ratio is not finite on the synthetic map")
    print("localization:", {k: round(float(v), 3) for k, v in loc.items()})
    print(f"bias attribution ratio: {bar:.3f}")

    rows = []
    for j, idx in enumerate(test_idx):
        split = "test_aligned" if idx in aligned_all else "test_conflicting"
        sid = f"{idx:04d}"
        rows.append({
            "subject_id": sid, "cell_id": CELL_ID, "family": "cnn", "seed": SEED, "split": split,
            "score_c0": float(logits[idx, 0]), "score_c1": float(logits[idx, 1]),
            "p_disease": float(F.softmax(torch.from_numpy(logits[idx]), 0)[1]),
            "p_disease_nobias": float(F.softmax(torch.from_numpy(logits_nb[idx]), 0)[1]),
        })
        rows.append({
            "subject_id": sid, "cell_id": CELL_ID, "family": "diffusion", "seed": SEED, "split": split,
            "score_c0": float(scores_test[j, 0]), "score_c1": float(scores_test[j, 1]),
            "p_disease": float(p_diff[j]), "p_disease_nobias": float(p_diff_nb[j]),
        })
    df = pd.DataFrame(rows, columns=PRED_COLUMNS)
    missing = [c for c in PRED_COLUMNS if c not in df.columns]
    assert not missing, f"prediction table missing columns: {missing}"
    assert df["p_disease"].between(0, 1).all(), "p_disease outside [0, 1]"
    pred_path = OUT_DIR / "smoke_predictions.csv"
    df.to_csv(pred_path, index=False)

    elapsed = time.time() - t0
    print(f"prediction table: {pred_path} rows={len(df)} cols={list(df.columns)}")
    print(f"elapsed {elapsed:.1f}s (budget {TIME_BUDGET_S:.0f}s)")
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
