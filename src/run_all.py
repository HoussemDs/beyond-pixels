"""Resumable per-cell pipeline: generate, encode, train, score, maps, metrics, stats, figures.

Every stage writes its own output and is skipped when that output already exists.
Stages that need SimBA data or pretrained weights stop with a message naming what is missing.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.utils.io import map_name, save_map
from src.utils.registry import load_registry
from src.utils.run_log import log_header, print_header

STAGES = ["generate", "encode", "train", "score", "maps", "metrics", "stats", "figures"]
DEFAULT_CELL = "pilot"
DIFF_STEPS = 20000
CNN_EPOCHS = 30
N_PAIRS = 64
LATENT_SPLITS = ("train", "val", "test_paired")
TEST_SPLIT = "test_paired"
LATENT_GRID = (20, 28, 20)
LATENT_CHANNELS = 3
DIFF_BASE = 32
CNN_IN_CH = 1
PRED_COLUMNS = ["subject_id", "cell_id", "family", "seed", "split",
                "score_c0", "score_c1", "p_disease", "p_disease_nobias"]


class StageUnavailable(RuntimeError):
    """A stage cannot run because data or pretrained weights are missing."""


def cell_paths(cell):
    base = ROOT / "outputs" / "cells" / cell
    return {
        "base": base,
        "data": base / "data",
        "latents": base / "latents" / f"{cell}_latents.pt",
        "ckpt": base / "ckpt",
        "maps": base / "maps",
        "log": base / "run_log.jsonl",
    }


TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"


def get_cell(cell):
    for entry in load_registry()["cells"]:
        if entry["cell_id"] == cell:
            return entry
    raise SystemExit(f"cell '{cell}' not found in registry/cell_registry.json")


def pick_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def diff_ckpt_dir(paths, seed):
    return paths["ckpt"] / f"seed{seed}" / "diffusion"


def cnn_ckpt_dir(paths, seed):
    return paths["ckpt"] / f"seed{seed}" / "cnn"


def latest_step(directory, pattern):
    best = -1
    if not directory.is_dir():
        return best
    rx = re.compile(pattern)
    for p in directory.iterdir():
        m = rx.match(p.name)
        if m:
            best = max(best, int(m.group(1)))
    return best


def diff_done(cell, paths, seed, steps):
    d = diff_ckpt_dir(paths, seed)
    return latest_step(d, rf"^{re.escape(cell)}_ckpt_(\d+)\.pt$") >= steps


def cnn_done(cell, paths, seed, epochs):
    d = cnn_ckpt_dir(paths, seed)
    return latest_step(d, rf"^{re.escape(cell)}_cnn_ckpt_(\d+)\.pt$") >= epochs - 1


def predictions_path(cell):
    return TABLES / f"{cell}_predictions.csv"


def metrics_path(cell):
    return TABLES / f"{cell}_metrics.csv"


def gaps_path(cell):
    return TABLES / f"{cell}_gaps.csv"


def seeds_for(cell_entry, override):
    if override:
        return override
    return [int(s) for s in cell_entry.get("seeds", [0])]


def log_run(paths, stage, args):
    paths["base"].mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now(timezone.utc).isoformat(), "stage": stage,
              "header": log_header("run_all.py"), "args": vars(args)}
    with open(paths["log"], "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def stage_done(stage, cell, paths, args, seeds):
    if stage == "generate":
        return (paths["data"] / cell / ".complete").exists()
    if stage == "encode":
        return paths["latents"].exists()
    if stage == "train":
        return all(diff_done(cell, paths, s, args.diff_steps) and cnn_done(cell, paths, s, args.cnn_epochs)
                   for s in seeds)
    if stage == "score":
        return predictions_path(cell).exists()
    if stage == "maps":
        return all((paths["maps"] / map_name(cell, fam, s, stg)).exists()
                   for s in seeds for fam, stg in (("diffusion", "native"), ("cnn", "gradcam")))
    if stage == "metrics":
        return metrics_path(cell).exists()
    if stage == "stats":
        return gaps_path(cell).exists()
    if stage == "figures":
        return (FIGURES / "dose_response.png").exists()
    raise ValueError(stage)


def describe(stage, cell, paths, args, seeds):
    if stage == "generate":
        return f"SimBA generation into {paths['data']}"
    if stage == "encode":
        return f"VAE latents to {paths['latents']}"
    if stage == "train":
        return f"diffusion ({args.diff_steps} steps) and CNN ({args.cnn_epochs} epochs) for seeds {seeds}"
    if stage == "score":
        return f"prediction table {predictions_path(cell)}"
    if stage == "maps":
        return f"native diffusion and Grad-CAM maps under {paths['maps']}"
    if stage == "metrics":
        return f"localization and shortcut metrics to {metrics_path(cell)}"
    if stage == "stats":
        return f"paired bootstrap, mixed model, Holm to {gaps_path(cell)}"
    return f"figures under {FIGURES}"


def stage_generate(cell, cell_entry, paths, args, seeds):
    from src.data.simba_gen import generate_cell
    try:
        cell_dir = generate_cell(cell, cell_entry, paths["data"])
    except RuntimeError as exc:
        raise StageUnavailable(f"generate needs the SimBA repo: {exc}") from exc
    (Path(cell_dir) / ".complete").write_text(datetime.now(timezone.utc).isoformat())


def stage_encode(cell, cell_entry, paths, args, seeds):
    import torch
    from torch.utils.data import DataLoader
    from src.data.dataset import SimBADataset
    from src.models.vae import encode_volumes, load_brain_vae

    if not (paths["data"] / cell / ".complete").exists():
        raise StageUnavailable(f"encode needs generated data under {paths['data'] / cell}; run --stage generate")
    device = pick_device()
    try:
        vae = load_brain_vae(device)
    except Exception as exc:
        raise StageUnavailable(f"could not load MONAI VAE weights from huggingface_hub: {exc}") from exc

    lat_all, lat_nb_all, labels, biases, sids, splits = [], [], [], [], [], []
    for split in LATENT_SPLITS:
        ds = SimBADataset(str(paths["data"]), cell, split)
        for batch in DataLoader(ds, batch_size=2, shuffle=False):
            img = batch["image"].float()
            lat = _to_numpy(encode_volumes(vae, img, device=device, batch_size=2))
            lat_all.append(lat)
            labels.extend(batch["label"].tolist())
            biases.extend(batch["bias_label"].tolist())
            sids.extend(list(batch["subject_id"]))
            splits.extend([split] * img.shape[0])
            if split == TEST_SPLIT:
                occluded = img * (1.0 - batch["mask_B"].float())
                lat_nb_all.append(_to_numpy(encode_volumes(vae, occluded, device=device, batch_size=2)))
    if not lat_all:
        raise StageUnavailable(f"no subjects found for cell {cell}")

    latents = np.concatenate(lat_all).astype(np.float16)
    nb = np.concatenate(lat_nb_all).astype(np.float16) if lat_nb_all else np.zeros((0,) + latents.shape[1:], np.float16)
    paths["latents"].parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "latents": torch.from_numpy(latents),
        "labels": torch.tensor(labels, dtype=torch.long),
        "bias_labels": torch.tensor(biases, dtype=torch.long),
        "subject_ids": sids,
        "split": splits,
        "latents_nobias_test": torch.from_numpy(nb),
    }, paths["latents"])


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def stage_train(cell, cell_entry, paths, args, seeds):
    from src.training.train_cnn import train_cnn
    from src.training.train_diffusion import train_diffusion

    if not paths["latents"].exists():
        raise StageUnavailable(f"train needs latents at {paths['latents']}; run --stage encode")
    for s in seeds:
        if not diff_done(cell, paths, s, args.diff_steps):
            train_diffusion(cell, str(paths["latents"]), str(diff_ckpt_dir(paths, s)),
                            steps=args.diff_steps, seed=s)
        if not cnn_done(cell, paths, s, args.cnn_epochs):
            if not (paths["data"] / cell / ".complete").exists():
                raise StageUnavailable(f"train_cnn needs generated data under {paths['data'] / cell}")
            train_cnn(cell, str(paths["data"]), str(cnn_ckpt_dir(paths, s)), seed=s, epochs=args.cnn_epochs)


def _load_latent_file(paths):
    import torch
    return torch.load(paths["latents"], map_location="cpu", weights_only=False)


def _load_diffusion(paths, seed, device):
    import torch
    from src.models.latent_unet import LatentUNet3D
    d = diff_ckpt_dir(paths, seed)
    step = latest_step(d, r"^.*_ckpt_(\d+)\.pt$")
    cands = [p for p in d.glob("*_ckpt_*.pt")]
    if step < 0 or not cands:
        raise StageUnavailable(f"no diffusion checkpoint in {d}; run --stage train")
    path = max(cands, key=lambda p: int(re.search(r"_ckpt_(\d+)\.pt$", p.name).group(1)))
    state = torch.load(path, map_location=device, weights_only=False)
    model = LatentUNet3D(in_ch=LATENT_CHANNELS, base=DIFF_BASE, num_classes=2).to(device)
    model.load_state_dict(state["ema"])
    return model.eval()


def _load_cnn(paths, seed, device):
    import torch
    from src.models.resnet import build_resnet18
    best = cnn_ckpt_dir(paths, seed)
    cands = list(best.glob("*_cnn_best.pt"))
    if not cands:
        raise StageUnavailable(f"no CNN weights in {best}; run --stage train")
    state = torch.load(cands[0], map_location=device, weights_only=False)
    model = build_resnet18(in_ch=CNN_IN_CH, n_classes=2).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def _cnn_probs(model, images, device):
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        logits = model(images.to(device).float())
    return logits.cpu().numpy(), F.softmax(logits, dim=1)[:, 1].cpu().numpy()


def stage_score(cell, cell_entry, paths, args, seeds):
    import torch
    from torch.utils.data import DataLoader
    from src.data.dataset import SimBADataset
    from src.models.latent_unet import LatentUNet3D
    from src.scoring.calibration import apply_calibrator, fit_calibrator
    from src.scoring.diffusion_scorer import class_scores

    data = _load_latent_file(paths)
    device = pick_device()
    labels_all = data["labels"].numpy()
    bias_all = data["bias_labels"].numpy()
    split_all = np.array(data["split"])
    sids_all = np.array(data["subject_ids"])
    lat = data["latents"].float()
    val_idx = np.flatnonzero(split_all == "val")
    test_idx = np.flatnonzero(split_all == TEST_SPLIT)
    lat_nb = data["latents_nobias_test"].float()

    test_ds = SimBADataset(str(paths["data"]), cell, TEST_SPLIT)
    rows = []
    for s in seeds:
        model = _load_diffusion(paths, s, device)
        scores_val = class_scores(model, lat[val_idx], n_pairs=N_PAIRS, seed=s)
        calibrator = fit_calibrator(scores_val, labels_all[val_idx])
        scores_test = class_scores(model, lat[test_idx], n_pairs=N_PAIRS, seed=s)
        scores_nb = class_scores(model, lat_nb, n_pairs=N_PAIRS, seed=s)
        p = apply_calibrator(calibrator, scores_test)
        p_nb = apply_calibrator(calibrator, scores_nb)
        for j, i in enumerate(test_idx):
            rows.append(_row(cell, sids_all[i], "diffusion", s, labels_all[i], bias_all[i],
                             scores_test[j], p[j], p_nb[j]))

        cnn = _load_cnn(paths, s, device)
        cnn_logits, cnn_p, cnn_p_nb = [], [], []
        for batch in DataLoader(test_ds, batch_size=4, shuffle=False):
            img = batch["image"].float()
            occl = img * (1.0 - batch["mask_B"].float())
            lg, pr = _cnn_probs(cnn, img, device)
            _, pr_nb = _cnn_probs(cnn, occl, device)
            cnn_logits.append(lg)
            cnn_p.append(pr)
            cnn_p_nb.append(pr_nb)
        cnn_logits = np.concatenate(cnn_logits)
        cnn_p = np.concatenate(cnn_p)
        cnn_p_nb = np.concatenate(cnn_p_nb)
        for j, i in enumerate(test_idx):
            rows.append(_row(cell, sids_all[i], "cnn", s, labels_all[i], bias_all[i],
                             cnn_logits[j], cnn_p[j], cnn_p_nb[j]))

    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=PRED_COLUMNS).to_csv(predictions_path(cell), index=False)


def _row(cell, sid, family, seed, label, bias, scores, p, p_nb):
    lab = int(label)
    b = int(bias)
    return {
        "subject_id": str(sid), "cell_id": cell, "family": family, "seed": seed,
        "split": "test_aligned" if lab == b else "test_conflicting",
        "score_c0": float(scores[0]), "score_c1": float(scores[1]),
        "p_disease": float(p), "p_disease_nobias": float(p_nb),
    }


def stage_maps(cell, cell_entry, paths, args, seeds):
    from torch.utils.data import DataLoader
    from src.data.dataset import SimBADataset
    from src.explanations.gradcam import grad_cam_3d
    from src.explanations.native_map import native_diffusion_map

    data = _load_latent_file(paths)
    device = pick_device()
    split_all = np.array(data["split"])
    test_idx = np.flatnonzero(split_all == TEST_SPLIT)
    lat = data["latents"].float()[test_idx]
    paths["maps"].mkdir(parents=True, exist_ok=True)
    test_ds = SimBADataset(str(paths["data"]), cell, TEST_SPLIT)

    for s in seeds:
        model = _load_diffusion(paths, s, device)
        native = native_diffusion_map(model, lat, n_pairs=N_PAIRS, seed=s)
        save_map(native, paths["maps"], cell, "diffusion", s, "native")

        cnn = _load_cnn(paths, s, device)
        target = cnn.layer4
        cams = []
        for batch in DataLoader(test_ds, batch_size=1, shuffle=False):
            x = batch["image"].float().to(device)
            cams.append(np.asarray(grad_cam_3d(cnn, target, x, class_index=1)))
        save_map(np.concatenate(cams), paths["maps"], cell, "cnn", s, "gradcam")


def stage_metrics(cell, cell_entry, paths, args, seeds):
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from src.data.dataset import SimBADataset
    from src.metrics.localization import localization_metrics
    from src.metrics.shortcut import bias_attribution_ratio
    from src.utils.io import load_map

    test_ds = SimBADataset(str(paths["data"]), cell, TEST_SPLIT)
    masks = []
    for batch in DataLoader(test_ds, batch_size=1, shuffle=False):
        masks.append((batch["subject_id"][0], batch["mask_D"].float(), batch["mask_B"].float()))

    rows = []
    for s in seeds:
        for family, stage in (("diffusion", "native"), ("cnn", "gradcam")):
            maps = load_map(paths["maps"], cell, family, s, stage).astype(float)
            for i, (sid, mD, mB) in enumerate(masks):
                attr = maps[i]
                tgt = attr.shape
                mD_r = (F.interpolate(mD[None], size=tgt, mode="area")[0, 0] > 0.5).numpy()
                mB_r = (F.interpolate(mB[None], size=tgt, mode="area")[0, 0] > 0.5).numpy()
                row = {"subject_id": str(sid), "cell_id": cell, "family": family, "seed": s}
                row.update(localization_metrics(attr, mD_r))
                row["bias_attribution_ratio"] = bias_attribution_ratio(attr, mB_r, mD_r)
                rows.append(row)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(metrics_path(cell), index=False)


def stage_stats(cell, cell_entry, paths, args, seeds):
    from src.stats.bootstrap import holm_adjust, paired_bootstrap_gap, random_intercept_model

    pred = pd.read_csv(predictions_path(cell), dtype={"subject_id": str})
    data = _load_latent_file(paths)
    label_map = {str(s): int(l) for s, l, sp in zip(data["subject_ids"], data["labels"].tolist(), data["split"])
                 if sp == TEST_SPLIT}
    pred["correct"] = [float((p > 0.5) == bool(label_map[str(sid)]))
                       for sid, p in zip(pred["subject_id"], pred["p_disease"])]
    gaps = paired_bootstrap_gap(pred, n_boot=2000, seed=0)
    gaps["p_holm"] = holm_adjust(gaps["p_value"].to_numpy())
    TABLES.mkdir(parents=True, exist_ok=True)
    gaps.to_csv(gaps_path(cell), index=False)
    fit = random_intercept_model(pred)
    (TABLES / f"{cell}_mixedlm.txt").write_text(str(fit.summary()))


def stage_figures(cell, cell_entry, paths, args, seeds):
    from src.figures.make_figures import make_all
    FIGURES.mkdir(parents=True, exist_ok=True)
    make_all(str(TABLES), str(FIGURES))


RUNNERS = {
    "generate": stage_generate,
    "encode": stage_encode,
    "train": stage_train,
    "score": stage_score,
    "maps": stage_maps,
    "metrics": stage_metrics,
    "stats": stage_stats,
    "figures": stage_figures,
}


def parse_args(argv):
    p = argparse.ArgumentParser(description="Run the diffusion-vs-CNN pipeline for one cell.")
    p.add_argument("--cell", default=DEFAULT_CELL)
    p.add_argument("--stage", default="all", choices=STAGES + ["all"])
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit without running stages")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="override registry seeds")
    p.add_argument("--diff-steps", type=int, default=DIFF_STEPS)
    p.add_argument("--cnn-epochs", type=int, default=CNN_EPOCHS)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    print_header("run_all.py")
    cell = args.cell
    cell_entry = get_cell(cell)
    seeds = seeds_for(cell_entry, args.seeds)
    paths = cell_paths(cell)
    stages = STAGES if args.stage == "all" else [args.stage]

    if args.dry_run:
        for stage in stages:
            state = "done" if stage_done(stage, cell, paths, args, seeds) else "pending"
            print(f"[dry-run] {stage:9s} {state:8s} {describe(stage, cell, paths, args, seeds)}")
        return 0

    rank = int(os.environ.get("RANK", "0"))
    for stage in stages:
        if rank != 0 and stage != "train":
            continue
        if stage_done(stage, cell, paths, args, seeds):
            print(f"[skip] {stage}: output already exists")
            continue
        print(f"[run] {stage}: {describe(stage, cell, paths, args, seeds)}")
        if rank == 0:
            log_run(paths, stage, args)
        try:
            RUNNERS[stage](cell, cell_entry, paths, args, seeds)
        except StageUnavailable as exc:
            print(f"[stop] {stage}: {exc}", file=sys.stderr)
            return 2
        print(f"[done] {stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
