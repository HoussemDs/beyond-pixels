"""Integrated gradients with a right Riemann sum over the straight-line path."""
import torch


def integrated_gradients(score_fn, x, baseline, steps=32):
    """score_fn maps a batch to per-sample scores; returns attributions shaped like x."""
    x = x.detach()
    baseline = torch.as_tensor(baseline, dtype=x.dtype, device=x.device).expand_as(x)
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        alpha = k / steps
        xi = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
        out = score_fn(xi)
        grad, = torch.autograd.grad(out.sum(), xi)
        total += grad
    return ((x - baseline) * total / steps).detach()
