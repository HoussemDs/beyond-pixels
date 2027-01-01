import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_encoding_vs_use as P


def test_twin_shift_and_gap_and_auroc():
    pair = np.array([-1., -1., 1., 1.]); own = pair + 3
    assert abs(P.twin_shift_z(own, pair) - 3.0) < 1e-9 and P.twin_shift_z(pair, pair) == 0
    c = np.array([1, 1, 0, 0, 1, 1.]); al = np.array([1, 1, 1, 0, 0, 0], bool)
    assert abs(P.gap_points(c, al) - 100 * (2 / 3 - 2 / 3)) < 1e-9
    assert P.auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0 and P.auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0


if __name__ == "__main__":
    P_ok = 0
    try: test_twin_shift_and_gap_and_auroc(); print("ok   test_twin_shift_and_gap_and_auroc")
    except AssertionError as e: print("FAIL", e); P_ok = 1
    sys.exit(P_ok)
