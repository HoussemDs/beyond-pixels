import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import equivalence_full as Q

rng = np.random.default_rng(0)
al = np.r_[np.ones(300, bool), np.zeros(200, bool)]


def test_identical_models_are_equivalent():
    c = (rng.random(500) < 0.85).astype(float)
    est, bs = Q.boot_diff(c, c, al, B=300)
    assert est == 0 and np.allclose(bs, 0) and Q.tost(bs, 3.3)[0]


def test_large_difference_not_equivalent_and_sign():
    a = np.where(al, 0.95, 0.40) ; b = np.where(al, 0.90, 0.85)
    ca = (rng.random(500) < a).astype(float); cb = (rng.random(500) < b).astype(float)
    est, bs = Q.boot_diff(ca, cb, al, B=400)
    assert est > 30 and not Q.tost(bs, 3.3)[0] and np.percentile(bs, 5) > 20


def test_gap_points_known():
    c = np.r_[np.ones(300), np.zeros(200)]
    assert abs(Q.gap_points(c, al) - 100) < 1e-9


def test_tost_interval_rule():
    assert Q.tost(np.linspace(-1, 1, 1001), 3.3)[0] and not Q.tost(np.linspace(-5, 5, 1001), 3.3)[0]


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
