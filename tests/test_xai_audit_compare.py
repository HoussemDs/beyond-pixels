import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import xai_audit_compare as U

rng = np.random.default_rng(0)
E = np.zeros(600); E[100:112] = 1.0


def test_identical_maps():
    m = rng.random(600) * 1e-5
    r = U.compare(m, m, E)
    assert r["spearman"] == 1 and r["maxabs_rel"] == 0 and r["dice64"] == 1 and r["d_auroc"] == 0 and r["d_mass"] == 0 and r["d_signedmass_rel"] == 0


def test_float16_storage_loses_precision_but_keeps_top():
    m = (rng.random(600) ** 4) * 1.7e-5
    q = m.astype(np.float16).astype(np.float32)
    r = U.compare(m, q, E)
    assert r["spearman"] > 0.97 and r["dice64"] > 0.9 and len(np.unique(q)) < len(np.unique(m))


def test_planted_metrics():
    m = E.copy()
    au, mass, sm = U.metrics(m, E)
    assert au == 1.0 and mass == 1.0 and sm == 12.0


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
