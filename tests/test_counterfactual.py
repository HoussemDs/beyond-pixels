"""Known-answer tests for src/xai/counterfactual.py (toy models, CPU, seconds): python tests/test_counterfactual.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.xai.counterfactual as CF  # noqa: E402

torch.manual_seed(0)
SH = (3, 4, 4, 4)
M = {0: torch.randn(*SH), 1: torch.randn(*SH)}


class OracleModel(torch.nn.Module):
    """Data distribution = a point mass at M[y] (y = null -> mean): the exact v-prediction is v = a eps_hat - s M[y] with eps_hat = (x - a M[y]) / s."""
    def forward(self, x, t, y):
        out = []
        for i in range(x.shape[0]):
            m = (M[0] + M[1]) / 2 if int(y[i]) == 2 else M[int(y[i])]
            a, s = CF.a_s(float(t[i]))
            eps = (x[i] - a * m) / s
            out.append(a * eps - s * m)
        return torch.stack(out)


class FixedPathModel(torch.nn.Module):
    """Ignores x: predicts the path of a fixed clean image x_true (x0_hat = x_true, eps_hat consistent with the input)."""
    def __init__(self, x_true):
        super().__init__(); self.x_true = x_true
    def forward(self, x, t, y):
        a, s = CF.a_s(float(t[0]))
        eps = (x - a * self.x_true) / s
        return a * eps - s * self.x_true


def test_x0_eps_roundtrip():
    x0, eps = torch.randn(2, *SH), torch.randn(2, *SH)
    for t in (0.1, 0.5, 0.9):
        a, s = CF.a_s(t)
        x_t, v = a * x0 + s * eps, a * eps - s * x0
        x0h, eh = CF.x0_eps_from_v(x_t, v, t)
        assert torch.allclose(x0h, x0, atol=1e-5) and torch.allclose(eh, eps, atol=1e-5)


def test_ddim_step_identity_and_composition():
    x0, eps = torch.randn(1, *SH), torch.randn(1, *SH)
    a, s = CF.a_s(0.4); x_t = a * x0 + s * eps; v = a * eps - s * x0
    assert torch.allclose(CF.ddim_step(x_t, v, 0.4, 0.4), x_t, atol=1e-5)
    a2, s2 = CF.a_s(0.7)
    assert torch.allclose(CF.ddim_step(x_t, v, 0.4, 0.7), a2 * x0 + s2 * eps, atol=1e-5)


def test_generator_A_oracle_returns_target_mean():
    m = OracleModel(); x0 = (M[0] + 0.3 * torch.randn(*SH))[None]
    eps = torch.randn_like(x0)
    out = CF.generator_A(m, x0, 1, 0.5, 1.0, eps)
    assert torch.allclose(out, M[1][None], atol=1e-4)


def test_generator_B_fixed_path_roundtrip_reproduces_x0():
    x0 = torch.randn(1, *SH)
    m = FixedPathModel(x0)
    out = CF.generator_B(m, x0, 0, 0, 0.5, 1.0, steps=10)
    assert torch.allclose(out, x0, atol=1e-3)


def test_generator_B_oracle_flips_to_target():
    m = OracleModel(); x0 = (M[0] + 0.1 * torch.randn(*SH))[None]
    out = CF.generator_B(m, x0, 0, 1, 0.5, 1.0, steps=10)
    assert (out - M[1][None]).abs().max() < (out - M[0][None]).abs().max() and (out - M[1][None]).abs().max() < 0.5


def test_guidance_identity_when_w_is_one_and_extrapolates():
    m = OracleModel(); x = torch.randn(1, *SH)
    v1 = CF.v_guided(m, x, 0.5, 1, 1.0)
    tb = torch.full((1,), 0.5); vc = m(x, tb, torch.tensor([1])); vn = m(x, tb, torch.tensor([2]))
    assert torch.allclose(v1, vc) and torch.allclose(CF.v_guided(m, x, 0.5, 1, 3.0), vn + 3 * (vc - vn), atol=1e-6)


def test_project_coeff_and_probe():
    d = torch.randn(*SH); delta = 0.7 * d[None].repeat(2, 1, 1, 1, 1)
    assert torch.allclose(CF.project_coeff(delta, d), torch.tensor([0.7, 0.7]), atol=1e-5)
    rng = np.random.default_rng(0); X = rng.standard_normal((200, 30)).astype(np.float32); y = (X[:, 0] > 0).astype(int)
    p = CF.probe_fit_arrays(X, y); acc = ((CF.probe_margin(p, X) > 0).astype(int) == y).mean()
    assert acc > 0.9


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
