"""Zero-shot diffusion classifier: denoising-error scoring over shared (t, eps) pairs with sequential stopping.

Latents are expected as (N, C, D, H, W) with time t in [0, 1]; the model is called as model(x_t, t, y).
"""

import math
import os

import numpy as np
import torch
from scipy import stats

NUM_CLASSES = 2
# Volumes per forward in the scorer. Default 8 = the protocol of every result so far. A larger batch only changes fp16
# rounding (batch composition), not the maths: switch it on via the env var only after the micro-benchmark and the
# prediction-diff check, and record it in the journal.
VOLUME_BATCH = int(os.environ.get("SCORER_VOLUME_BATCH", "8"))


def _device_of(model):
    return next(model.parameters()).device


def _as_float_tensor(latents, device):
    if isinstance(latents, np.ndarray):
        latents = torch.from_numpy(latents.astype(np.float32))
    return latents.float().to(device)


def make_pairs(shape, n, t_min, t_max, seed, device):
    """Return n shared (t, eps) pairs with t stratified over [t_min, t_max]."""
    g = torch.Generator().manual_seed(seed)
    strata = torch.randperm(n, generator=g).float()
    jitter = torch.rand(n, generator=g)
    t = t_min + (t_max - t_min) * (strata + jitter) / n
    eps = torch.randn((n, *shape), generator=g)
    return t.to(device), eps.to(device)


@torch.no_grad()
def _errors_for_pair(model, x0, t_val, eps, device, volume_batch=None, amp=None):
    """Squared v-prediction error per volume and class, shape (N, NUM_CLASSES)."""
    use_amp = device.type == "cuda" if amp is None else amp
    volume_batch = volume_batch or VOLUME_BATCH
    a = math.cos(math.pi / 2 * float(t_val))
    s = math.sin(math.pi / 2 * float(t_val))
    out = []
    for start in range(0, x0.shape[0], volume_batch):
        xb = x0[start:start + volume_batch]
        nb = xb.shape[0]
        x_t = a * xb + s * eps
        v = a * eps - s * xb
        # Classes are stacked along the batch axis so one forward covers all labels.
        x_rep = x_t.repeat(NUM_CLASSES, 1, 1, 1, 1)
        y = torch.arange(NUM_CLASSES, device=device).repeat_interleave(nb)
        t_batch = torch.full((nb * NUM_CLASSES,), float(t_val), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            pred = model(x_rep, t_batch, y)
        err = ((pred.float() - v.repeat(NUM_CLASSES, 1, 1, 1, 1)) ** 2).flatten(1).mean(1)
        out.append(err.view(NUM_CLASSES, nb).T)
    return torch.cat(out, dim=0)


@torch.no_grad()
def class_scores(model, latents, n_pairs=64, t_min=0.02, t_max=0.98, seed=0):
    """Mean squared denoising error per class, shape (N, 2), using shared (t, eps) pairs."""
    model.eval()
    device = _device_of(model)
    x0 = _as_float_tensor(latents, device)
    t, eps = make_pairs(x0.shape[1:], n_pairs, t_min, t_max, seed, device)
    acc = torch.zeros(x0.shape[0], NUM_CLASSES, device=device)
    for i in range(n_pairs):
        acc += _errors_for_pair(model, x0, t[i], eps[i], device)
    return (acc / n_pairs).cpu().numpy()


@torch.no_grad()
def sequential_decide(model, latents, batch=8, min_pairs=16, max_pairs=128, seed=0,
                      t_min=0.02, t_max=0.98, confidence=0.99):
    """Per-volume class decisions with a two-sided confidence stop on the mean error difference.

    The difference is err(class 0) - err(class 1); a volume stops once the confidence
    interval of its mean excludes zero, after at least min_pairs pairs. Pairs are consumed
    in blocks of `batch`. Returns (decisions, pairs_used), both shape (N,).
    """
    model.eval()
    device = _device_of(model)
    x0 = _as_float_tensor(latents, device)
    n_vol = x0.shape[0]
    t, eps = make_pairs(x0.shape[1:], max_pairs, t_min, t_max, seed, device)
    z = stats.norm.ppf(0.5 + confidence / 2)

    sums = np.zeros(n_vol)
    sq_sums = np.zeros(n_vol)
    counts = np.zeros(n_vol, dtype=int)
    active = np.ones(n_vol, dtype=bool)

    for start in range(0, max_pairs, batch):
        act = np.flatnonzero(active)
        if act.size == 0:
            break
        x_act = x0[torch.as_tensor(act, device=device)]
        stop_at = min(start + batch, max_pairs)
        for i in range(start, stop_at):
            e = _errors_for_pair(model, x_act, t[i], eps[i], device)
            d = (e[:, 0] - e[:, 1]).double().cpu().numpy()
            sums[act] += d
            sq_sums[act] += d * d
            counts[act] += 1

        n_act = counts[act].astype(float)
        mean = sums[act] / n_act
        var = np.maximum(sq_sums[act] / n_act - mean * mean, 0.0) * n_act / np.maximum(n_act - 1, 1)
        se = np.sqrt(var / n_act)
        enough = counts[act] >= min_pairs
        confident = np.abs(mean) > z * se
        exhausted = counts[act] >= max_pairs
        active[act[enough & (confident | exhausted)]] = False

    final_mean = sums / np.maximum(counts, 1)
    decisions = (final_mean > 0).astype(int)
    return decisions, counts


@torch.no_grad()
def pair_errors(model, latents, t, eps, amp=None):
    """Per-pair squared v-error for explicit (t, eps) draws: float32 array (N, n_pairs, NUM_CLASSES).

    Pass the same (t, eps) for an image and its paired no_bias image so the two are scored on identical noise.
    """
    model.eval()
    device = _device_of(model)
    x0 = _as_float_tensor(latents, device)
    out = np.zeros((x0.shape[0], len(t), NUM_CLASSES), dtype=np.float32)
    for i in range(len(t)):
        out[:, i] = _errors_for_pair(model, x0, t[i], eps[i], device, amp=amp).cpu().numpy()
    return out
