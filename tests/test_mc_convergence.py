import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mc_convergence as M

rng = np.random.default_rng(0)
t = rng.random(64)


def test_strata_subset():
    idx = M.strata_subset(t, 8, rng)
    assert len(set(idx)) == 8
    o = np.argsort(t)
    pos = np.searchsorted(np.sort(idx), 0)  # distinct and one per stratum:
    ranks = np.array([np.where(o == i)[0][0] for i in idx])
    assert sorted(ranks // 8) == list(range(8))


def test_halves_disjoint_and_stratified():
    a, b = M.stratified_halves(t, rng)
    assert len(a) == len(b) == 32 and not set(a) & set(b) and len(set(a) | set(b)) == 64
    o = np.argsort(t); ra = np.array([np.where(o == i)[0][0] for i in a]); rb = np.array([np.where(o == i)[0][0] for i in b])
    assert np.abs(np.sort(ra) - np.sort(rb)).max() == 1


def test_spearman_brown_and_known_reliability():
    assert abs(M.spearman_brown(0.5) - 2 / 3) < 1e-12 and M.spearman_brown(1.0) == 1.0
    # signal + independent noise per half: true reliability of the mean of 2 halves = SB(r)
    s = rng.standard_normal(5000); ha = s + rng.standard_normal(5000); hb = s + rng.standard_normal(5000)
    r = M.pearson(ha, hb); assert abs(r - 0.5) < 0.03


def test_margins():
    err = np.zeros((2, 4, 2)); err[:, :, 0] = 3; err[:, :, 1] = 1
    assert (M.margins(err, np.array([0, 2])) == 2).all()


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
