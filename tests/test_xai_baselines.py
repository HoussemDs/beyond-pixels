"""Known-answer tests for scripts/xai_baselines.py (plan v10 Step 0). python tests/test_xai_baselines.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import xai_baselines as B  # noqa: E402

G = B.GRID
rng = np.random.default_rng(0)
brain = np.zeros(G, bool); brain[3:19, 3:24, 3:17] = True
mask = np.zeros(G, bool); mask[6:8, 8:10, 8:10] = True  # 8 blocks, inside the brain


def test_deep_interior():
    d = B.deep_interior(brain, 3)
    assert d.sum() > 0 and not (d & ~brain).any()
    assert not d[3, 10, 10] and d[11, 13, 10]
    assert B.deep_interior(brain, 1).sum() > d.sum()


def test_valid_shifts_inside_region_and_exclude_zero():
    sh = B.valid_shifts(mask, brain, 200, rng)
    assert len(sh) == 200 and not (sh == 0).all(1).any()
    idx = np.argwhere(mask)
    for s in sh[:50]:
        c = idx + s
        assert brain[c[:, 0], c[:, 1], c[:, 2]].all()
    deep = B.deep_interior(brain, 3)
    shd = B.valid_shifts(mask, deep, 100, rng)
    for s in shd[:50]:
        c = idx + s
        assert deep[c[:, 0], c[:, 1], c[:, 2]].all()


def test_shifted_mass_planted_and_uniform():
    sh = B.valid_shifts(mask, brain, 400, rng)
    planted = B.norm_brain(mask.astype(float), brain)
    obs = planted[mask].sum()
    nul = B.shifted_mass(planted, mask, sh)
    assert obs == 1.0 and (nul >= obs).mean() == 0.0   # a map that sits on the mask: p = 0
    uni = B.norm_brain(np.ones(G), brain)
    nul = B.shifted_mass(uni, mask, sh)
    assert np.allclose(nul, nul[0])                      # flat map: every placement identical
    # random maps: p-values roughly uniform
    ps = []
    for _ in range(300):
        m = B.norm_brain(rng.random(G), brain)
        n = B.shifted_mass(m, mask, sh)
        ps.append((n >= m[mask].sum()).mean())
    assert abs(np.mean(ps) - 0.5) < 0.06 and np.mean(np.array(ps) < 0.05) < 0.1


def test_mirror():
    mir = B.mirror_mask(mask, brain)
    assert mir.sum() == mask.sum()
    c = int(round(np.indices(G)[0][brain].mean()))
    assert set(np.argwhere(mir)[:, 0]) == set(2 * c - np.argwhere(mask)[:, 0])  # reflected about the brain centre
    assert B.mirror_mask(mir, brain).sum() == mask.sum() and np.array_equal(B.mirror_mask(mir, brain), mask)  # involution
    assert (mir & brain).sum() == mir.sum()


def test_rank_accuracy_and_pointing():
    m = B.norm_brain(mask.astype(float) + 0.001 * rng.random(G), brain)
    assert B.rank_accuracy(m, mask) == 1.0
    assert B.rank_accuracy(-m, mask) < 0.5
    assert B.pointing_game_energy(B.norm_brain(mask.astype(float), brain), mask) == 1.0


def test_baselines_nonneg_and_shape():
    z = rng.standard_normal((3,) + G)
    b = B.make_baselines(z, brain, rng, shuf_map=np.ones(G))
    for k, v in b.items():
        assert v.shape == G and (v >= 0).all(), k


def test_auroc_planted():
    assert B.auroc(mask.astype(float).ravel(), mask.ravel()) == 1.0 and B.auroc(np.ones(G).ravel(), mask.ravel()) == 0.5


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try:
                fn(); print("ok  ", k)
            except AssertionError as e:
                f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
