import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import xai_stability as S

rng = np.random.default_rng(0)


def test_spearman():
    a = rng.random(500)
    assert abs(S.spearman(a, a * 3 + 1) - 1) < 1e-12 and abs(S.spearman(a, -a) + 1) < 1e-12
    assert abs(S.spearman(a, rng.random(500))) < 0.15 and np.isnan(S.spearman(np.ones(5), a[:5]))


def test_dice_and_ties():
    a = rng.random(400)
    assert S.topk_dice(a, a, 64) == 1.0
    b = np.zeros(400); b[np.argsort(a)[:100]] = 1; b += 0.001 * rng.random(400)
    assert S.topk_dice(a, b, 64) == 0.0 or S.topk_dice(a, -a, 64) == 0.0
    assert abs(S.topk_dice(a, rng.random(400), 64) - 64 / 400) < 0.08
    assert S.distinct_fraction(np.ones(10)) == 0.1 and S.distinct_fraction(a) == 1.0


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
