import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import band_faithfulness as W

rng = np.random.default_rng(0)


def test_band_groups_and_merge():
    t = rng.random(64)
    g = W.band_groups(t, 8)
    assert [len(x) for x in g] == [8] * 8 and set(np.concatenate(g)) == set(range(64))
    assert t[g[0]].max() <= t[g[1]].min() and t[g[6]].max() <= t[g[7]].min()
    m = W.merge4(g)
    assert [len(x) for x in m] == [16] * 4 and set(m[0]) == set(g[0]) | set(g[1])


def test_partial_rho_known():
    z = rng.standard_normal(400); x = z + 0.3 * rng.standard_normal(400)
    assert abs(W.partial_rho(x, z + 1e-6 * rng.standard_normal(400), z)) < 0.2
    assert W.partial_rho(x, x + 0.1 * z, z) > 0.8
    e, lo, hi = W.boot_partial(x, x + 0.1 * z, z, 100, rng)
    assert lo <= hi and lo - 0.01 <= e <= hi + 0.01


def test_band_margin():
    err = np.zeros((2, 4, 2)); err[:, :, 0] = 3; err[:, :, 1] = 1
    assert (W.band_margin(err, np.array([0, 1])) == 2).all()


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
