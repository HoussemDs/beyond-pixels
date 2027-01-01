import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import twin_invariance as T


def test_shift_zero_when_invariant():
    m = np.array([1., -1., 2., -2.])
    s, z, f, w = T.shifts_from_margins(m, m, (m > 0).astype(int), (m > 0).astype(int), np.array([1, 0, 1, 0]))
    assert (s == 0).all() and not f.any() and not w.any()


def test_shift_sign_and_flip():
    pair = np.array([-1., -1., 1., 1.])           # twin predictions 0,0,1,1
    own = pair + 3.0                              # bias pushes to class 1 by +3
    lab = np.array([0, 0, 1, 1])
    s, z, f, w = T.shifts_from_margins(own, pair, (own > 0).astype(int), (pair > 0).astype(int), lab)
    assert (s == 3).all() and (z > 0).all()
    assert f.tolist() == [True, True, False, False]
    assert w.tolist() == [True, True, False, False]  # healthy subjects pushed to disease


def test_group_acc():
    lab = np.array([0, 0, 1, 1, 0, 1]); bia = np.array([0, 1, 0, 1, 1, 1]); cor = np.array([1, 0, 1, 1, 0, 1.])
    g = T.group_acc(lab, bia, cor)
    assert g["acc_c0_b1"] == 0.0 and g["worst_group_acc"] == 0.0 and g["acc_c1_b1"] == 1.0
    assert abs(g["balanced_acc"] - np.mean([1, 0, 1, 1])) < 1e-9


def test_boot_ci_covers_mean():
    x = np.random.default_rng(1).normal(2, 1, 300)
    lo, hi = T.boot_ci(x, 500)
    assert lo < x.mean() < hi and hi - lo < 0.4


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
