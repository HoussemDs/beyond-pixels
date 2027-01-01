"""Native diffusion explanation: class-conditional denoising error differences on the latent grid."""
import math

import numpy as np
import torch

_S = 0.008


def alpha_bar(t):
    return torch.cos((t + _S) / (1 + _S) * math.pi / 2) ** 2


def noise_latents(x0, t, eps):
    a = alpha_bar(t).reshape(-1, *([1] * (x0.dim() - 1)))
    return a.sqrt() * x0 + (1 - a).sqrt() * eps


def sample_pairs(n, shape, t_min, t_max, seed):
    gen = torch.Generator().manual_seed(seed)
    t = t_min + (t_max - t_min) * torch.rand(n, generator=gen)
    eps = torch.randn((n, *shape), generator=gen)
    return t, eps


@torch.no_grad()
def native_diffusion_map(model, latents, n_pairs=64, seed=0, t_min=0.02, t_max=0.98, batch=8):
    """Per-volume map of err(class 0) - err(class 1), channel-averaged, shape (N, D, H, W).

    Positive values mean class 1 denoises better, i.e. evidence for class 1.
    The same (t, eps) pairs are shared across both classes and all volumes.
    """
    model.eval()
    device = latents.device
    t_all, eps_all = sample_pairs(n_pairs, latents.shape[1:], t_min, t_max, seed)
    out = []
    for start in range(0, latents.shape[0], batch):
        x0 = latents[start:start + batch]
        b = x0.shape[0]
        acc = torch.zeros_like(x0)
        y = torch.cat([torch.zeros(b, dtype=torch.long), torch.ones(b, dtype=torch.long)]).to(device)
        for t, eps in zip(t_all, eps_all):
            tt = t.to(device).expand(b)
            e = eps.to(device).unsqueeze(0).expand_as(x0)
            xt = noise_latents(x0, tt, e)
            pred = model(torch.cat([xt, xt]), torch.cat([tt, tt]), y)
            err = (pred - torch.cat([e, e])) ** 2
            acc += err[:b] - err[b:]
        out.append((acc / n_pairs).mean(dim=1))
    return torch.cat(out).cpu().numpy().astype(np.float32)
