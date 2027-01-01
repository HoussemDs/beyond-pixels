"""Known-answer tests for the XAI metrics (plan v10, Step 0). numpy only, runs in seconds: python tests/test_xai_known_answers.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import xai_metrics as X  # noqa: E402

rng = np.random.default_rng(0)
G = 600
E = np.zeros(G); E[100:112] = 1.0
mask = E >= 0.25 * E.max()
brain = np.ones(G, bool)


def test_auroc_planted_shuffled_ties():
    assert X.auroc(E + 0.01 * rng.random(G), mask) == 1.0
    assert X.auroc(-E, mask) == 0.0
    assert X.auroc(np.ones(G), mask) == 0.5
    a = [X.auroc(rng.random(G), mask) for _ in range(400)]
    assert abs(np.mean(a) - 0.5) < 0.02
    assert np.isnan(X.auroc(np.ones(G), np.zeros(G, bool)))


def test_subject_metrics_planted_and_random():
    planted = {"m": {"signed": E.copy(), "abs": E.copy()}}
    r = X.subject_metrics(planted, E, brain)
    assert r["m|auroc_0.25"] == 1.0 and r["m|mass_0.25"] == 1.0 and r["m|topk_0.25"] == 1.0 and r["m|signedmass_0.25"] == 12.0
    ms, ts = [], []
    for _ in range(300):
        v = rng.random(G)
        o = X.subject_metrics({"m": {"signed": v, "abs": v}}, E, brain)
        ms.append(o["m|mass_0.25"]); ts.append(o["m|topk_0.25"])
    assert abs(np.mean(ms) - 12 / G) < 0.004 and abs(np.mean(ts) - 12 / G) < 0.01
    # background must not matter: put the bias inside brain and huge mass outside
    br = np.zeros(G, bool); br[:300] = True
    v = np.zeros(G); v[100:112] = 1.0; v[400:500] = 50.0
    o = X.subject_metrics({"m": {"signed": v, "abs": v}}, E, br)
    assert o["m|mass_0.25"] == 1.0 and o["m|auroc_0.25"] == 1.0


def test_signed_mass_sign():
    v = {"m": {"signed": -E, "abs": E}}
    assert X.subject_metrics(v, E, brain)["m|signedmass_0.25"] == -12.0


def test_gini():
    assert abs(X.gini(np.ones(100))) < 1e-9
    one = np.zeros(100); one[7] = 1
    assert abs(X.gini(one) - 0.99) < 1e-9
    assert np.isnan(X.gini(np.zeros(10)))


def test_recovery():
    n = len(X.LEVELS)
    assert abs(X.recovery(np.full(n, 5.0), 0.0, 5.0) - 1.0) < 1e-6      # full recovery
    assert abs(X.recovery(np.zeros(n), 0.0, 5.0)) < 1e-6                # none
    half = X.recovery(np.full(n, 2.5), 0.0, 5.0)
    assert abs(half - 0.5) < 1e-6
    assert np.isnan(X.recovery(np.zeros(n), 1.0, 1.0))                  # no causal effect


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                f(); print("ok  ", k)
            except AssertionError as e:
                fails += 1; print("FAIL", k, e)
    sys.exit(1 if fails else 0)
