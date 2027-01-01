"""RQ4 (plan v10, R4): latent-space class-flip counterfactuals of a latent diffusion classifier and their population-direction (TEA-style) metrics.
Schedule of the project: x_t = a x0 + s eps with a = cos(pi t / 2), s = sin(pi t / 2), v-prediction (v = a eps - s x0), so x0_hat = a x_t - s v and
eps_hat = s x_t + a v. Label index NUM_CLASSES is the null label (classifier-free guidance: v = v_null + w (v_cond - v_null)).
Generators (declared grid: t0 in {0.3, 0.5, 0.7}, cfg w in {1, 3, 7.5}, 10 DDIM steps each way; headline cell t0 = 0.5, w = 3):
  A  single-step: noise the image to t0 with a fixed eps, predict x0_hat with the TARGET class and guidance w.
  B  DDIM inversion to t0 under the ORIGINAL class (no guidance), then DDIM denoising under the TARGET class with guidance w.
Metrics are in latent space and never touch conflicting or counterfactual test data for any choice: directions come from train and val latents only.
  eff_D = <delta, d_D> / <d_D, d_D> signed towards the target class (d_D = class 1 minus class 0 mean difference of clean latents): 1 = a full disease step;
  bias_change = <delta, d_B> / <d_B, d_B> (d_B = mean of biased minus twin latents, bias subjects): 0 ideal for a class flip, positive adds bias;
  tea(...) of src/metrics/counterfactual.py on the channel-summed |delta| per block with the disease atlas mask D and the subject's bias support B;
  validity = fraction of edits a probe fitted on clean (no_bias) train latents assigns to the target class.
The minimum detectable effect is limited by the small bias mask (about 12 of 11,880 voxels): null results are reported. Tests: tests/test_counterfactual.py."""
import math

import numpy as np
import torch

NUM_CLASSES = 2
GRID_T0 = (0.3, 0.5, 0.7)
GRID_W = (1.0, 3.0, 7.5)
HEADLINE = (0.5, 3.0)


def a_s(t):
    return math.cos(math.pi / 2 * float(t)), math.sin(math.pi / 2 * float(t))


def x0_eps_from_v(x_t, v, t):
    a, s = a_s(t)
    return a * x_t - s * v, s * x_t + a * v


def ddim_step(x_t, v, t, t_next):
    """Deterministic DDIM step of a v-prediction model from time t to t_next (either direction)."""
    x0h, eph = x0_eps_from_v(x_t, v, t)
    a2, s2 = a_s(t_next)
    return a2 * x0h + s2 * eph


@torch.no_grad()
def v_guided(model, x, t, y, w):
    """v for label y with classifier-free guidance weight w (w == 1: conditional only)."""
    tb = torch.full((x.shape[0],), float(t), device=x.device)
    yc = torch.full((x.shape[0],), int(y), device=x.device, dtype=torch.long)
    vc = model(x, tb, yc)
    if w == 1.0:
        return vc
    yn = torch.full_like(yc, NUM_CLASSES)
    vn = model(x, tb, yn)
    return vn + w * (vc - vn)


@torch.no_grad()
def generator_A(model, x0, y_target, t0, w, eps):
    """Single-step edit: x0_hat at t0 from the noised image with the target class."""
    a, s = a_s(t0)
    x_t = a * x0 + s * eps
    v = v_guided(model, x_t, t0, y_target, w)
    return x0_eps_from_v(x_t, v, t0)[0]


@torch.no_grad()
def generator_B(model, x0, y_orig, y_target, t0, w, steps=10):
    """DDIM inversion to t0 under the original class (w = 1), then denoising under the target class with guidance w."""
    ts = np.linspace(0.0, t0, steps + 1)
    x = x0.clone()
    for i in range(steps):  # invert: predictions at the current (lower) time, step up
        v = v_guided(model, x, max(ts[i], 1e-4), y_orig, 1.0)
        x = ddim_step(x, v, max(ts[i], 1e-4), ts[i + 1])
    for i in range(steps, 0, -1):  # denoise
        v = v_guided(model, x, ts[i], y_target, w)
        x = ddim_step(x, v, ts[i], ts[i - 1])
    return x


def project_coeff(delta, d):
    """<delta, d> / <d, d> for tensors or arrays of the same trailing shape; leading dim = subjects."""
    dd = float((d * d).sum())
    return (delta.reshape(len(delta), -1) * d.reshape(1, -1)).sum(1) / dd


def probe_fit_arrays(X, y, C=0.01):
    """Standardised L2 logistic probe on flattened clean latents (Gate 1b setting). Returns dict of numpy arrays."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=300).fit(sc.transform(X), y)
    return {"mu": sc.mean_.astype(np.float32), "sd": sc.scale_.astype(np.float32), "w": clf.coef_[0].astype(np.float32), "b": np.float32(clf.intercept_[0])}


def probe_margin(p, X):
    return ((X - p["mu"]) / p["sd"]) @ p["w"] + p["b"]
