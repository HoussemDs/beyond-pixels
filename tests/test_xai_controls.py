import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import xai_controls as K

rng = np.random.default_rng(0)


def test_boot_mean_diff():
    a = rng.normal(1.0, 0.1, 200); b = rng.normal(0.0, 0.1, 200)
    e, lo, hi, n = K.boot_mean_diff(a, b)
    assert abs(e - 1) < 0.05 and lo < e < hi and n == 200 and lo > 0.9
    e0, lo0, hi0, _ = K.boot_mean_diff(a, a)
    assert e0 == 0 and lo0 == 0 and hi0 == 0


def test_paired_rows_uses_common_subjects():
    idx = [f"s{i}" for i in range(50)]
    b = pd.DataFrame({"model:native|mass": rng.random(50) + 1, "model:native|auroc": 0.9, "model:native|mass_mirror": 0.1}, index=idx)
    c = pd.DataFrame({"model:native|mass": rng.random(30), "model:native|auroc": 0.5, "model:native|mass_mirror": 0.1}, index=idx[10:40])
    r = K.paired_rows(b, c, "model:native", "b", "c")[0]
    assert r["n_common"] == 30 and r["mass_diff"] > 0.5 and r["auroc_diff"] > 0.39


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
