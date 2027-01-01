"""Class-flip counterfactuals: DDIM inversion under the null label, then conditional regeneration."""
import numpy as np
import torch

from src.explanations.native_map import alpha_bar


def _ddim_step(model, x, t_from, t_to, y, eta, gen):
    a_from = alpha_bar(t_from)
    a_to = alpha_bar(t_to)
    eps = model(x, t_from.expand(x.shape[0]), y)
    x0 = (x - (1 - a_from).sqrt() * eps) / a_from.sqrt()
    # eta > 0 only in regeneration; the stochastic term is what the seed controls.
    sigma = eta * torch.sqrt((1 - a_to) / (1 - a_from) * (1 - a_from / a_to))
    direction = torch.sqrt((1 - a_to - sigma ** 2).clamp(min=0)) * eps
    if eta > 0:
        noise = torch.randn(x.shape, generator=gen).to(x.device)
        return a_to.sqrt() * x0 + direction + sigma * noise
    return a_to.sqrt() * x0 + direction


@torch.no_grad()
def class_flip_counterfactual(model, latents, target_class, n_steps=50, seed=0,
                              eta=0.0, t_min=0.02, t_max=0.98, batch=8):
    """Returns counterfactual latents (N, C, D, H, W) as float32 numpy."""
    model.eval()
    device = latents.device
    null = getattr(model, 'num_classes', 2)
    ts = torch.linspace(t_min, t_max, n_steps)
    gen = torch.Generator().manual_seed(seed)
    out = []
    for start in range(0, latents.shape[0], batch):
        x = latents[start:start + batch]
        b = x.shape[0]
        y_null = torch.full((b,), null, dtype=torch.long, device=device)
        y_tgt = torch.full((b,), int(target_class), dtype=torch.long, device=device)
        for i in range(n_steps - 1):
            x = _ddim_step(model, x, ts[i].to(device), ts[i + 1].to(device), y_null, 0.0, gen)
        for i in reversed(range(n_steps - 1)):
            x = _ddim_step(model, x, ts[i + 1].to(device), ts[i].to(device), y_tgt, eta, gen)
        out.append(x)
    return torch.cat(out).cpu().numpy().astype(np.float32)
