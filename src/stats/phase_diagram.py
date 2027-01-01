"""Gaussian-process boundary model over (correlation, effect_ratio) and the next acquisition point."""
import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["correlation", "effect_ratio"]
TARGET = "diffusion_beats_cnn"
# Stage B acquisition protocol, fixed BEFORE Stage B starts (analysis-plan rule 6; also written there with its date).
# Highest GP classification uncertainty near the boundary, never a cell that already ran, stop after this many cells.
ACQUISITION_RULE = {"rule": "closest predicted P to 0.5 among cells not yet run", "max_cells": 5, "min_cells": 3,
                    "fixed_on": "2026-11-14"}


def fit_boundary_gp(df, seed=0):
    """Fit P(diffusion beats CNN | correlation, effect_ratio). Returns None if one outcome class is absent."""
    d = df.dropna(subset=FEATURES + [TARGET])
    if d.empty:
        return None
    y = d[TARGET].astype(int).to_numpy()
    if np.unique(y).size < 2:
        return None
    X = d[FEATURES].to_numpy(dtype=float)
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=[1.0, 1.0], length_scale_bounds=(1e-2, 1e2))
    gp = make_pipeline(StandardScaler(), GaussianProcessClassifier(kernel=kernel, random_state=seed))
    gp.fit(X, y)
    return gp


def next_acquisition(gp, grid, already_run=None, n_acquired=0):
    """Grid point whose predicted P(diffusion beats CNN) is closest to 0.5, excluding cells that already ran (a point is
    "already run" if it matches a row of `already_run` on (correlation, effect_ratio)). Raises once ACQUISITION_RULE's
    max_cells acquisitions are done, so the stopping point cannot be moved after seeing results."""
    if gp is None:
        raise ValueError("boundary model is unfitted: needs both outcome classes in the data")
    if n_acquired >= ACQUISITION_RULE["max_cells"]:
        raise RuntimeError(f"stopping rule reached: {ACQUISITION_RULE['max_cells']} acquisitions already made")
    g = np.asarray(grid, dtype=float)
    if already_run is not None and len(already_run):
        done = np.asarray(already_run, dtype=float).reshape(-1, g.shape[1])
        keep = ~np.array([np.any(np.all(np.isclose(done, row), axis=1)) for row in g])
        g = g[keep]
        if len(g) == 0:
            raise ValueError("every grid point has already been run")
    p = gp.predict_proba(g)[:, 1]
    return g[int(np.nanargmin(np.abs(p - 0.5)))]


def dose_response_slopes(df, n_boot=2000, seed=0):
    """Dose-response, per family: logistic regression of correctness on the training correlation among CONFLICTING
    subjects (the shortcut penalty grows as the slope becomes more negative). Returns {family: slope} and the slope
    difference diffusion minus CNN with a subject-cluster bootstrap 95% interval.
    df columns: family ('diffusion'/'cnn'), correlation, subject_id, correct (0/1), split ('test_conflicting' rows used)."""
    from sklearn.linear_model import LogisticRegression

    d = df[df["split"] == "test_conflicting"].dropna(subset=["correlation", "correct"])
    subjects = np.array(sorted(d["subject_id"].unique()))
    rng = np.random.default_rng(seed)

    def slope(part):
        if part["correct"].nunique() < 2 or part["correlation"].nunique() < 2:
            return np.nan
        # `correct` may be a fraction (seed-averaged within subject): fit each row as weight c on 1 and weight 1-c on 0
        # (17 Nov fix: .astype(int) truncated every non-unanimous subject to 0)
        x = part[["correlation"]].to_numpy(float)
        c = part["correct"].to_numpy(float)
        X = np.vstack([x, x])
        y = np.r_[np.ones(len(c), int), np.zeros(len(c), int)]
        w = np.r_[c, 1.0 - c]
        keep = w > 0
        m = LogisticRegression(C=1e6, max_iter=1000).fit(X[keep], y[keep], sample_weight=w[keep])
        return float(m.coef_[0, 0])

    est = {fam: slope(d[d["family"] == fam]) for fam in ("diffusion", "cnn")}
    by_subj = {s_: g for s_, g in d.groupby("subject_id")}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(subjects, size=len(subjects), replace=True)
        boot = d.iloc[0:0]
        import pandas as pd
        boot = pd.concat([by_subj[s_] for s_ in pick], ignore_index=True)
        sd, sc = slope(boot[boot["family"] == "diffusion"]), slope(boot[boot["family"] == "cnn"])
        if np.isfinite(sd) and np.isfinite(sc):
            diffs.append(sd - sc)
    lo, hi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan))
    return {"slopes": est, "diff_diffusion_minus_cnn": est["diffusion"] - est["cnn"], "ci_low": float(lo), "ci_high": float(hi),
            "n_boot_used": len(diffs)}
