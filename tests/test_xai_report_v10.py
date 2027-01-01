import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import xai_report_v10 as R

rng = np.random.default_rng(0)


def test_parse_name():
    assert R.parse_name("00000_0.57_S_-0.109_D_0.567_B.nii.gz") == (-0.109, 0.567) and np.isnan(R.parse_name("x")[0])


def test_partial_known_answers():
    z = rng.standard_normal((400, 2)); x = z[:, 0] + 0.3 * rng.standard_normal(400)
    y_z_only = z[:, 0] + 0.001 * rng.standard_normal(400)           # y depends only on the covariate: partial rho about 0
    assert abs(R.partial_multi(x, y_z_only, z)) < 0.2
    y_x = x + 0.2 * z[:, 0]                                         # y really depends on x
    assert R.partial_multi(x, y_x, z) > 0.8
    assert R.partial_multi(x, -y_x, z) < -0.8


def test_perm_null_uniform_when_no_effect():
    ps = []
    for _ in range(40):
        z = rng.standard_normal((120, 1)); x = rng.standard_normal(120); y = rng.standard_normal(120)
        ps.append(R.boot_and_perm(x, y, z, 20, 199, rng)[3])
    assert np.mean(np.array(ps) < 0.05) < 0.2 and 0.3 < np.mean(ps) < 0.7


def test_holm():
    a = R.holm([0.01, 0.04, 0.03])
    assert np.allclose(a, [0.03, 0.06, 0.06])


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
