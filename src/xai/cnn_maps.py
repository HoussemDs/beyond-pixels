"""CNN attribution with the same completeness property as the diffusion maps (plan section 6, XAI core).

Integrated gradients of the logit margin f(x) = logit(class 1) - logit(class 0) (positive = evidence for disease, same sign as
the diffusion map) from a zero baseline (the z-scored volume has background 0, so zero is the natural "no information" input):

    IG(v) = x(v) * mean_k  grad f(k/K x)(v),   sum_v IG(v) = f(x) - f(0) (completeness, checked and returned per subject).

Raw voxel maps are 5.7 M voxels per subject, too big to keep, so they are SUM-pooled over 8 x 8 x 8 blocks onto the VAE latent
grid (22 x 27 x 20): pooling by sums keeps completeness exact and makes CNN and diffusion maps live on the same grid. The
sum of absolute values per block is saved too (pooling signed values cancels, so |pooled| is NOT the pooled |IG|). Nothing is
reduced to a single metric here; maps are saved raw so any metric can be applied afterwards.

Also here: Grad-CAM of the same margin (layer4, upsampled to the latent grid), cascading parameter randomisation (Adebayo
sanity check) and counterfactual patching curves: replace the top-k attributed 8^3 blocks of the own image by the same blocks
of its paired no_bias image (an exact, in-distribution counterfactual fill) and record the margin. All forward and backward
passes use micro-batches of 1 (the 14 Nov probe showed a T4 holds batch 2 at about 7 GB; chunk 4 ran out of memory on 16 Nov).
"""
import numpy as np
import torch
import torch.nn.functional as F

BLOCK = 8
LEVELS = (2, 4, 8, 16, 32, 64, 128)  # number of blocks patched (one latent voxel = one block; M_B is about 12 blocks)


def margin(model, x):
    out = model(x)
    return out[:, 1] - out[:, 0]


def _ig_grad_sum(model, x, alphas, chunk, amp, loss_scale):
    """Sum over the alphas of grad f(alpha x). OOM backoff: halves the chunk down to 1 and retries the same alphas."""
    dev = x.device
    grad_sum = torch.zeros_like(x)
    i = 0
    while i < len(alphas):
        a = alphas[i:i + chunk].view(-1, 1, 1, 1, 1)
        xi = None
        try:
            xi = (a * x).requires_grad_(True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                f = margin(model, xi).float().sum()
            g, = torch.autograd.grad(f * loss_scale, xi)
            g = g.float() / loss_scale
        except torch.OutOfMemoryError:
            xi = f = g = None
            torch.cuda.empty_cache()
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            continue
        if not torch.isfinite(g).all():
            raise FloatingPointError("non-finite gradient (fp16 overflow or underflow handling failed)")
        grad_sum += g.sum(0, keepdim=True)
        i += len(a)
    return grad_sum


def integrated_gradients(model, x, steps=16, chunk=1, block=BLOCK, amp=False, loss_scale=256.0):
    """x: (1, 1, D, H, W) z-scored, padded to a multiple of `block`.
    Returns dict: map (signed sum-pooled), abs (sum-pooled |IG|), resid, delta = f(x)-f(0), fx = f(x)."""
    model.eval()
    dev = next(model.parameters()).device
    x = x.to(dev).float()
    alphas = (torch.arange(steps, device=dev).float() + 0.5) / steps  # midpoint rule
    grad_sum = _ig_grad_sum(model, x, alphas, chunk, amp, loss_scale if amp else 1.0)
    ig = x * grad_sum / steps
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
        fx = float(margin(model, x).float())
        f0 = float(margin(model, torch.zeros_like(x)).float())
    resid = float(ig.sum()) - (fx - f0)
    return {"map": (F.avg_pool3d(ig, block) * block ** 3)[0, 0].cpu().numpy().astype(np.float32),
            "abs": (F.avg_pool3d(ig.abs(), block) * block ** 3)[0, 0].cpu().numpy().astype(np.float32),
            "resid": resid, "delta": fx - f0, "fx": fx}


def grad_cam(model, x, out_shape, amp=False):
    """Signed Grad-CAM of the margin at layer4 (not rectified, so both signs survive), trilinearly upsampled to out_shape."""
    model.eval()
    dev = next(model.parameters()).device
    x = x.to(dev).float()
    store = {}
    h = model.layer4.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        xi = x.clone().requires_grad_(True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            f = margin(model, xi).float().sum()
        act = store["a"]
        g, = torch.autograd.grad(f, act)
    finally:
        h.remove()
    w = g.float().mean(dim=(2, 3, 4), keepdim=True)
    cam = (w * act.float().detach()).sum(1, keepdim=True)
    cam = F.interpolate(cam, size=tuple(out_shape), mode="trilinear", align_corners=False)
    return cam[0, 0].cpu().numpy().astype(np.float32)


def block_energy(x_own, x_pair, block=BLOCK):
    """Sum of squared (own - paired) z-scored differences per block: the exact bias support on the latent grid
    (replaces the approximate thresholded M_B). x: (1,1,D,H,W)."""
    d = (x_own.float() - x_pair.float()) ** 2
    return (F.avg_pool3d(d, block) * block ** 3)[0, 0].cpu().numpy().astype(np.float32)


_CASCADE = ("fc", "layer4", "layer3", "layer2", "layer1", "conv1+bn1")


def randomize_(model, upto, seed=0):
    """Cascading parameter randomisation from the output towards the input (Adebayo et al.): re-initialise the modules in
    _CASCADE[:upto + 1] in place (upto = 0 randomises only fc). BatchNorm statistics are reset too."""
    torch.manual_seed(seed)
    for name in _CASCADE[:upto + 1]:
        for part in name.split("+"):
            for m in getattr(model, part).modules():
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
                if hasattr(m, "reset_running_stats"):
                    m.reset_running_stats()
    return _CASCADE[upto]


def block_order(attr, fx, kind, rng=None):
    """Indices of blocks (flat, C order) in the order they are patched. attr: pooled maps dict-like with 'map' and 'abs'.
    morf_signed: most evidence FOR the model's own decision first (sign of f(x) times the signed map);
    lerf_signed: most evidence AGAINST first; morf_abs: largest |attribution| first; random: seeded permutation."""
    if kind == "random":
        return rng.permutation(attr["map"].size)
    s = np.sign(fx) if fx != 0 else 1.0
    if kind == "morf_signed":
        return np.argsort(-(s * attr["map"]).ravel(), kind="stable")
    if kind == "lerf_signed":
        return np.argsort((s * attr["map"]).ravel(), kind="stable")
    if kind == "morf_abs":
        return np.argsort(-attr["abs"].ravel(), kind="stable")
    raise ValueError(kind)


def patched_margins(model, x_own, x_pair, order, levels=LEVELS, block=BLOCK, amp=False):
    """Margin after replacing the first k blocks of `order` of the own image by the paired image, for each k in levels."""
    dev = next(model.parameters()).device
    x_own, x_pair = x_own.to(dev).float(), x_pair.to(dev).float()
    gshape = tuple(s // block for s in x_own.shape[2:])
    out = []
    with torch.no_grad():
        for k in levels:
            m = torch.zeros(int(np.prod(gshape)), dtype=torch.bool)
            m[torch.from_numpy(np.ascontiguousarray(order[:k]))] = True
            m = m.view(1, 1, *gshape).to(dev)
            for ax in (2, 3, 4):
                m = m.repeat_interleave(block, dim=ax)
            x = torch.where(m, x_pair, x_own)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                out.append(float(margin(model, x).float()))
    return out
