import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import multiverse as M

rng = np.random.default_rng(0)


def test_partial_linear():
    z = rng.standard_normal((500, 1)); x = z[:, 0] + 0.3 * rng.standard_normal(500)
    assert abs(M.partial_linear(x, z[:, 0] + 0.001 * rng.standard_normal(500), z)) < 0.2
    assert M.partial_linear(x, x + 0.2 * z[:, 0], z) > 0.9


if __name__ == "__main__":
    try: test_partial_linear(); print("ok   test_partial_linear")
    except AssertionError as e: print("FAIL", e); sys.exit(1)
