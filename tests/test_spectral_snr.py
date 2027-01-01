import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import spectral_snr as S


def test_parseval_orthonormal():
    x = np.random.default_rng(0).standard_normal((3,) + S.GRID)
    assert abs(S.power_spectrum(x).sum() - (x ** 2).sum()) < 1e-6 * (x ** 2).sum()


def test_white_noise_power_is_one_per_mode():
    x = np.random.default_rng(1).standard_normal((50, 1) + S.GRID)
    p = np.mean([S.power_spectrum(v) for v in x], 0)
    assert abs(p.mean() - 1) < 0.02


def test_t_star():
    assert abs(S.t_star(1.0, 1.0) - 0.5) < 1e-12         # SNR 1 at t=0.5 (cot^2(pi/4)=1)
    assert S.t_star(1e6, 1.0) > 0.99 and S.t_star(0.0, 1.0) == 0.0
    assert S.t_star(4.0, 1.0) > S.t_star(1.0, 1.0) > S.t_star(1.0, 2.0)
    for P in (0.3, 2.0, 9.0):                           # defining equation: cot^2(pi t*/2) * P == tau
        t = S.t_star(P, 1.0); assert abs(P / math.tan(math.pi * t / 2) ** 2 - 1.0) < 1e-9


def test_shells_cover_all_modes():
    idx, r, e = S.shell_index()
    assert idx.min() == 0 and idx.max() == S.NSHELL - 1 and idx.size == np.prod(S.GRID)


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
