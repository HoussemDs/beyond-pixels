"""Class-conditional latent denoiser: v-prediction, AdamW, EMA, cosine LR, resumable checkpoints.

Expects latents_path to be a torch file holding {"latents": (N, 3, 20, 28, 20) float, "labels": (N,) int}.
Time t is sampled in (0, 1); the model is called as model(x_t, t, y), with y == NUM_CLASSES as the null label.
"""

import copy
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from src.models.latent_unet import LatentUNet3D
from src.training.balance import group_weights, pairs_from_csv
from src.utils import dist as dsys
from src.utils.run_log import print_header

NUM_CLASSES = 2
KEEP_LAST_CKPTS = 3


def _load_latents(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    latents = data["latents"].float()
    labels = data["labels"].long()
    if latents.shape[0] != labels.shape[0]:
        raise ValueError("latents and labels differ in length")
    return latents, labels


def _latest_ckpt(out_dir, cell_id):
    pat = re.compile(rf"^{re.escape(cell_id)}_ckpt_(\d+)\.pt$")
    best = None
    for p in Path(out_dir).glob(f"{cell_id}_ckpt_*.pt"):
        m = pat.match(p.name)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), p)
    return best


def _save_atomic(path, state):
    tmp = path.parent / (path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _prune(out_dir, cell_id):
    pat = re.compile(rf"^{re.escape(cell_id)}_ckpt_(\d+)\.pt$")
    found = sorted(
        ((int(m.group(1)), p) for p in Path(out_dir).iterdir() if (m := pat.match(p.name))),
        key=lambda x: x[0],
    )
    for _, p in found[:-KEEP_LAST_CKPTS]:
        p.unlink()


def _lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = min((step - warmup) / max(1, total - warmup), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def _ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def latent_augment(x0, shift, scale, noise, noise_sd):
    """Light latent-space augmentation, the diffusion counterpart of the CNN arm `aug` (train_cnn._augment): sub-voxel
    translation of up to 3 mm (3/8 of a latent voxel, the VAE downsamples 8x) by trilinear resampling, global intensity scale
    1 +- 5%, additive Gaussian noise of 2% of the latent standard deviation. NO flips (the bias sits in the left putamen).
    shift (B,3) in latent voxels, scale (B,), noise like x0; all drawn by the caller so the batch is a function of (seed, step)."""
    import torch.nn.functional as F
    B, _, D, H, W = x0.shape
    theta = torch.zeros(B, 3, 4)
    theta[:, :, :3] = torch.eye(3)
    # affine_grid works in (x=W, y=H, z=D) order with normalised coordinates in [-1, 1]
    theta[:, 0, 3] = shift[:, 2] * 2.0 / W
    theta[:, 1, 3] = shift[:, 1] * 2.0 / H
    theta[:, 2, 3] = shift[:, 0] * 2.0 / D
    grid = F.affine_grid(theta, list(x0.shape), align_corners=True)
    out = F.grid_sample(x0.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out * scale.view(B, 1, 1, 1, 1) + noise_sd * noise


def train_diffusion(cell_id, latents_path, out_dir, steps, seed, ckpt_every_min=20,
                    batch_size=8, lr=1e-4, weight_decay=1e-2, ema_decay=0.999,
                    label_dropout=0.1, grad_ckpt=False, log_every=100, tracker=None, aug="none", balance_csv=None):
    """Train the latent denoiser and return the path of the final checkpoint.

    batch_size is per GPU. Under torchrun with N ranks the global batch is batch_size * N, and each rank
    trains on its slice of the same global batch, so results do not depend on the GPU count.
    """
    rank, world, device = dsys.setup()
    main = dsys.is_main(rank)
    out_dir = Path(out_dir)
    if main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print_header("train_diffusion")
    use_amp = device.type == "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)

    latents, labels = _load_latents(latents_path)
    n = latents.shape[0]
    weights = None
    if balance_csv:  # group-balanced sampling: class x bias groups of the training rows drawn equally
        names = torch.load(latents_path, map_location="cpu", weights_only=True)["filenames"]
        weights = group_weights(pairs_from_csv(list(names), balance_csv, labels.tolist()))
    latent_sd = float(latents.std())
    global_batch = batch_size * world

    model = LatentUNet3D(in_ch=3, base=32, num_classes=NUM_CLASSES).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    net = DDP(model, device_ids=[device.index] if use_amp else None) if world > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = max(1, min(200, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_factor(s, warmup, steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    latest = _latest_ckpt(out_dir, cell_id)
    final_path = None
    if latest is not None:
        step, final_path = latest
        state = torch.load(final_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        if main:
            print(f"resumed {cell_id} from step {step}")

    interval = ckpt_every_min * 60.0
    last_save = time.monotonic()
    run_loss, run_n = 0.0, 0
    t_log = time.monotonic()
    model.train()
    lo, hi = rank * batch_size, (rank + 1) * batch_size

    while step < steps:
        # Per-step generator makes the global batch a function of (seed, step), so resumes and GPU counts match.
        g = torch.Generator().manual_seed(seed * 1_000_003 + step)
        if weights is None:
            idx = torch.randint(0, n, (global_batch,), generator=g)
        else:
            idx = torch.multinomial(weights, global_batch, replacement=True, generator=g)
        noise_y = torch.rand(global_batch, generator=g) < label_dropout
        t_all = torch.rand(global_batch, generator=g).clamp(1e-3, 1 - 1e-3)
        eps_all = torch.randn((global_batch,) + tuple(latents.shape[1:]), generator=g)
        if aug == "light":  # drawn AFTER the draws above, so aug="none" runs reproduce earlier checkpoints exactly
            sh_all = (torch.rand((global_batch, 3), generator=g) * 2 - 1) * (3.0 / 8.0)
            sc_all = 1.0 + 0.05 * torch.randn(global_batch, generator=g)
            nz_all = torch.randn((global_batch,) + tuple(latents.shape[1:]), generator=g)
        idx = idx[lo:hi]
        x0 = latents[idx]
        if aug == "light":
            x0 = latent_augment(x0, sh_all[lo:hi], sc_all[lo:hi], nz_all[lo:hi], 0.02 * latent_sd)
        y = labels[idx].clone()
        y[noise_y[lo:hi]] = NUM_CLASSES
        t = t_all[lo:hi]
        eps = eps_all[lo:hi]

        shape = (batch_size, 1, 1, 1, 1)
        ang = (math.pi / 2) * t
        a = torch.cos(ang).view(shape)
        s = torch.sin(ang).view(shape)
        x_t = (a * x0 + s * eps).to(device, non_blocking=True)
        v_target = (a * eps - s * x0).to(device, non_blocking=True)
        t_dev = t.to(device)
        y_dev = y.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            if grad_ckpt:
                pred = checkpoint(net, x_t, t_dev, y_dev, use_reentrant=False)
            else:
                pred = net(x_t, t_dev, y_dev)
            loss = F.mse_loss(pred.float(), v_target)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        _ema_update(ema, model, min(ema_decay, (1 + step) / (10 + step)))

        run_loss += loss.item()
        run_n += 1
        if main and step % log_every == 0:
            avg = run_loss / run_n
            elapsed = time.monotonic() - t_log
            print(f"step {step} loss {avg:.5f} lr {sched.get_last_lr()[0]:.2e}")
            if tracker is not None:
                mem = torch.cuda.max_memory_allocated() / 2**20 if use_amp else 0.0
                tracker.log({"train/loss": avg, "train/lr": sched.get_last_lr()[0],
                             "perf/samples_per_s": global_batch * run_n / elapsed,
                             "perf/gpu_mem_peak_mb": mem}, step=step)
            run_loss, run_n = 0.0, 0
            t_log = time.monotonic()

        due = dsys.broadcast_bool(time.monotonic() - last_save >= interval or step == steps, device, world)
        if due:
            if main:
                final_path = out_dir / f"{cell_id}_ckpt_{step}.pt"
                _save_atomic(final_path, {
                    "step": step,
                    "cell_id": cell_id,
                    "seed": seed,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                })
                _prune(out_dir, cell_id)
                if tracker is not None:
                    tracker.log({"checkpoint/step": step}, step=step)
            dsys.barrier(world)
            last_save = time.monotonic()
            model.train()

    dsys.cleanup(world)
    return final_path
