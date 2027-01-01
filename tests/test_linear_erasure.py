import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import linear_erasure as Ee

rng = np.random.default_rng(0)


def test_top_subspace_recovers_planted_direction_and_projection_removes_it():
    d = rng.standard_normal(200); d /= np.linalg.norm(d)
    D = np.outer(1 + 0.1 * rng.standard_normal(60), d) + 0.01 * rng.standard_normal((60, 200))
    V = Ee.top_subspace(D, 1)
    assert abs(abs(V[0] @ d) - 1) < 0.01 and abs(np.linalg.norm(V[0]) - 1) < 1e-9
    X = rng.standard_normal((30, 200)) + 5 * d
    Xp = Ee.project_out(X, V)
    assert np.abs(Xp @ V[0]).max() < 1e-9 and np.abs(Xp @ d).max() < 0.2
    assert np.allclose(Ee.project_out(Xp, V), Xp)  # idempotent


def test_random_subspace_orthonormal():
    V = Ee.random_subspace(100, 4, rng)
    assert np.allclose(V @ V.T, np.eye(4), atol=1e-9)


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
