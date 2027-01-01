"""Exact voxel decomposition of the zero-shot diffusion classifier (plan section 6, XAI core).

The classifier score for one noise pair (t, eps) is d = err(class 0) - err(class 1), where err(c) is the mean over channels
and latent voxels of the squared v-prediction error. Positive d means evidence for class 1 (disease), the same sign as the
decision rule in diffusion_scorer.sequential_decide. Since err is a mean over (C, D, H, W), d is EXACTLY the sum over voxels of

    m(v) = sum_c [e0(c, v) - e1(c, v)] / (C * D * H * W),

so the map is complete by construction: sum_v m(v) = d, no approximation. Pairs are sorted by t and split into n_bands equal
count noise bands, giving a (band, D, H, W) map per subject; averaging the bands gives the overall map whose voxel sum equals
the subject's mean score difference. Raw maps are saved (float16), never reduced to one metric here, so any metric can be
computed later. The voxel grid is the VAE latent grid (22 x 27 x 20, 8 mm per voxel).
"""
import math

import numpy as np
import torch

from src.scoring.diffusion_scorer import NUM_CLASSES, _as_float_tensor, _device_of, make_pairs  # noqa: F401


@torch.no_grad()
def _diff_map_for_pair(model, x0, t_val, eps, device, volume_batch, amp):
    """(N, D, H, W) float32 map m(v) for one (t, eps) pair, same forward pass as the scorer."""
    a, s = math.cos(math.pi / 2 * float(t_val)), math.sin(math.pi / 2 * float(t_val))
    out = []
    for start in range(0, x0.shape[0], volume_batch):
        xb = x0[start:start + volume_batch]
        nb = xb.shape[0]
        x_t = a * xb + s * eps
        v = a * eps - s * xb
        x_rep = x_t.repeat(NUM_CLASSES, 1, 1, 1, 1)
        y = torch.arange(NUM_CLASSES, device=device).repeat_interleave(nb)
        t_batch = torch.full((nb * NUM_CLASSES,), float(t_val), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            pred = model(x_rep, t_batch, y)
        e = (pred.float() - v.repeat(NUM_CLASSES, 1, 1, 1, 1)) ** 2  # (2*nb, C, D, H, W)
        c = e.shape[1]
        denom = c * int(np.prod(e.shape[2:]))
        e = e.view(NUM_CLASSES, nb, *e.shape[1:])
        out.append(((e[0] - e[1]).sum(1) / denom).cpu())  # (nb, D, H, W)
    return torch.cat(out, 0)


@torch.no_grad()
def diffusion_maps(model, latents, t, eps, n_bands=4, volume_batch=4, amp=None):
    """Return (band_maps float32 (N, n_bands, D, H, W), band_edges, scores (N,)) for explicit shared (t, eps) draws.

    scores = sum_v of the mean-over-bands map = mean over all pairs of d (identical to the scorer's score difference).
    Use the same (t, eps) for an image and its paired no_bias image (see eval_real.py) so the two are scored on identical noise.
    """
    model.eval()
    device = _device_of(model)
    amp = device.type == "cuda" if amp is None else amp
    x0 = _as_float_tensor(latents, device)
    if len(t) % n_bands != 0 or n_bands < 1:
        raise ValueError(f"n_pairs {len(t)} must be divisible by n_bands {n_bands} (band means equal the scorer mean only then)")
    order = np.argsort(t.detach().cpu().numpy())
    groups = np.array_split(order, n_bands)  # equal-count bands, ordered from low to high noise
    edges = [(float(t[g].min()), float(t[g].max())) for g in groups]
    band = torch.zeros((x0.shape[0], n_bands, *x0.shape[2:]), dtype=torch.float32)
    for bi, g in enumerate(groups):
        for i in g:
            band[:, bi] += _diff_map_for_pair(model, x0, t[i], eps[i], device, volume_batch, amp)
        band[:, bi] /= len(g)
    overall = band.mean(1)  # bands hold equal numbers of pairs up to +-1, exact when n_pairs % n_bands == 0
    return band.numpy(), edges, overall.flatten(1).sum(1).numpy()
