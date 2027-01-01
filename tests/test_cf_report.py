import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cf_report as C

rng = np.random.default_rng(0)


def mk(model, shift):
    rows = []
    for s in range(40):
        for gen in "AB":
            for t0 in (0.5,):
                for cfg in (3.0,):
                    rows.append({"model": model, "subject": f"s{s}", "gen": gen, "t0": t0, "cfg": cfg, "eff_D": shift + 0.1 * rng.standard_normal(), "bias_change": 0.0, "tea_effectiveness": 0.1,
                                 "tea_amplification": 1.0, "valid": 1.0, "edit_norm_ratio": 1.0})
    return pd.DataFrame(rows)


def test_table_and_paired():
    df = pd.concat([mk("cf_a", 1.0), mk("cf_b", 0.0)])
    t = C.table(df)
    assert set(t.model) == {"cf_a", "cf_b"} and t.headline.all() and abs(t[t.model == "cf_a"].eff_D.iloc[0] - 1) < 0.1
    p = C.paired(df, "cf_a", "cf_b")
    assert (p.n_common == 40).all() and (p.eff_D_diff > 0.9).all() and (p.eff_D_lo > 0.8).all()


def test_mde():
    x = rng.standard_normal(100)
    assert abs(C.mde(x) - 1.96 * x.std(ddof=1) / 10) < 1e-12


if __name__ == "__main__":
    f = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            try: fn(); print("ok  ", k)
            except AssertionError as e: f += 1; print("FAIL", k, e)
    sys.exit(1 if f else 0)
