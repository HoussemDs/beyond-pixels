"""Subject-level paired bootstrap, cell-level random intercept model and Holm correction."""
import warnings

import numpy as np
import pandas as pd

ALIGNED = "test_aligned"
CONFLICTING = "test_conflicting"
DIFFUSION = "diffusion"
CNN = "cnn"
POOLED = "pooled"
DIFF_LABEL = "diffusion_minus_cnn"
REQUIRED = ("subject_id", "cell_id", "family", "correct", "split")
OUT_COLUMNS = ["cell_id", "contrast", "gap", "ci_low", "ci_high", "p_value", "n_aligned", "n_conflicting"]


def _check_columns(df, required):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"prediction table missing columns: {missing}")


def _nanmean(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(x, axis=axis)


def _unit_keys(df):
    """Resampling unit = the test subject only. Seeds (and draws, noise seeds) are averaged WITHIN a subject first, so more
    seeds never add pseudo-subjects (analysis-plan rule 5: seed counts are never the uncertainty estimate). Before 14 Nov
    the unit was subject x seed, which counted every seed as extra sample size."""
    return df["subject_id"].astype(str)


def _split_matrix(part, families):
    # One row per resampling unit; families share the unit axis so the bootstrap is paired across them.
    units = sorted(part["unit"].unique())
    index = {u: i for i, u in enumerate(units)}
    mats = {}
    for fam in families:
        vals = np.full(len(units), np.nan)
        agg = part[part["family"] == fam].groupby("unit")["correct"].mean()
        for unit, value in agg.items():
            vals[index[unit]] = value
        mats[fam] = vals
    mats["_units"] = tuple(units)
    return mats


def _p_value(boot):
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return np.nan
    p = 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())
    return float(min(1.0, max(p, 1.0 / boot.size)))


def _ci(boot):
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def _count(vals):
    return int(np.isfinite(vals).sum())


def _shared_idx(cache, tag, units, n_boot, rng):
    """One set of resampled subject indices per distinct subject list, reused by EVERY cell: cells share the same test
    subjects, so independent per-cell resamples would understate the pooled uncertainty (they are not independent)."""
    key = (tag, tuple(units))
    if key not in cache:
        cache[key] = rng.integers(0, len(units), size=(n_boot, len(units)))
    return cache[key]


def _cell_bootstrap(cell_df, n_boot, rng, cache=None):
    cache = {} if cache is None else cache
    families = sorted(cell_df["family"].unique())
    cell_df = cell_df.assign(unit=_unit_keys(cell_df))
    aligned = cell_df[cell_df["split"] == ALIGNED]
    conflicting = cell_df[cell_df["split"] == CONFLICTING]
    boots, points, counts = {}, {}, {}
    if aligned.empty or conflicting.empty:
        return boots, points, counts
    mats_a = _split_matrix(aligned, families)
    mats_c = _split_matrix(conflicting, families)
    idx_a = _shared_idx(cache, "a", mats_a["_units"], n_boot, rng)
    idx_c = _shared_idx(cache, "c", mats_c["_units"], n_boot, rng)
    for fam in families:
        boots[fam] = _nanmean(mats_a[fam][idx_a], axis=-1) - _nanmean(mats_c[fam][idx_c], axis=-1)
        points[fam] = _nanmean(mats_a[fam]) - _nanmean(mats_c[fam])
        counts[fam] = (_count(mats_a[fam]), _count(mats_c[fam]))
    if DIFFUSION in boots and CNN in boots:
        boots[DIFF_LABEL] = boots[DIFFUSION] - boots[CNN]
        points[DIFF_LABEL] = points[DIFFUSION] - points[CNN]
        counts[DIFF_LABEL] = counts[DIFFUSION]
    return boots, points, counts


def _row(cell, contrast, point, boot, counts):
    lo, hi = _ci(boot)
    return {
        "cell_id": cell,
        "contrast": contrast,
        "gap": float(point),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": _p_value(boot),
        "n_aligned": counts[0],
        "n_conflicting": counts[1],
    }


def paired_bootstrap_gap(df, n_boot=2000, seed=0):
    """Per-cell and pooled aligned-minus-conflicting gaps with subject-level bootstrap intervals.

    Resamples subjects within each cell and split, with the same draws shared across families,
    so the diffusion-minus-CNN contrast is paired. Returns one row per cell and contrast.
    """
    _check_columns(df, REQUIRED)
    d = df[df["split"].isin([ALIGNED, CONFLICTING])].dropna(subset=["correct"]).copy()
    d["correct"] = d["correct"].astype(float)
    rng = np.random.default_rng(seed)
    rows = []
    collected = {}
    cache = {}
    for cell, cdf in d.groupby("cell_id"):
        boots, points, counts = _cell_bootstrap(cdf, n_boot, rng, cache)
        for contrast, boot in boots.items():
            rows.append(_row(cell, contrast, points[contrast], boot, counts[contrast]))
            collected.setdefault(contrast, []).append((boot, points[contrast], counts[contrast]))
    for contrast, items in collected.items():
        stacked = np.vstack([b for b, _, _ in items])
        boot = _nanmean(stacked, axis=0)
        point = _nanmean(np.array([p for _, p, _ in items]))
        counts = (sum(c[0] for _, _, c in items), sum(c[1] for _, _, c in items))
        rows.append(_row(POOLED, contrast, point, boot, counts))
    return pd.DataFrame(rows, columns=OUT_COLUMNS)


def _collapse_seeds(d):
    """One row per (cell, family, subject, split): seeds, draws and noise seeds averaged within the subject."""
    keys = ["cell_id", "family", "subject_id", "split"] + [c for c in ("correlation",) if c in d.columns]
    return d.groupby(keys, as_index=False)["correct"].mean()


def random_intercept_model(df):
    """Fit correct ~ conflict * diffusion (+ conflict * diffusion * correlation when a `correlation` column with at
    least two levels is present) with a random intercept per cell (statsmodels MixedLM). Seeds are averaged within
    subject first. The diffusion-minus-CNN gap is minus the conflict:diffusion coefficient; the plan's key term, family by
    correlation, is conflict:diffusion:correlation. With only a handful of cells the cell variance is poorly
    identified: treat it as descriptive and use `family_gap_gee` (subject-clustered SEs) for inference.
    """
    import statsmodels.formula.api as smf

    _check_columns(df, REQUIRED)
    d = df[df["split"].isin([ALIGNED, CONFLICTING])].dropna(subset=["correct"]).copy()
    if d.empty:
        raise ValueError("no aligned or conflicting rows to fit the mixed model")
    d["correct"] = d["correct"].astype(float)
    d = _collapse_seeds(d)
    d["conflict"] = (d["split"] == CONFLICTING).astype(int)
    d["diffusion"] = (d["family"] == DIFFUSION).astype(int)
    formula = "correct ~ conflict * diffusion"
    if "correlation" in d.columns and d["correlation"].nunique() >= 2:
        formula = "correct ~ conflict * diffusion * correlation"
    model = smf.mixedlm(formula, d, groups=d["cell_id"].astype(str))
    return model.fit(reml=True)


def family_gap_gee(df):
    """Same fixed effects as random_intercept_model but with GEE and SEs clustered on the test subject (the same subjects
    appear in every cell and family, so rows are not independent). Linear probability scale, exchangeable working
    correlation, robust (sandwich) covariance. Returns the fitted statsmodels GEE result."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    _check_columns(df, REQUIRED)
    d = df[df["split"].isin([ALIGNED, CONFLICTING])].dropna(subset=["correct"]).copy()
    d["correct"] = d["correct"].astype(float)
    d = _collapse_seeds(d)
    d["conflict"] = (d["split"] == CONFLICTING).astype(int)
    d["diffusion"] = (d["family"] == DIFFUSION).astype(int)
    formula = "correct ~ conflict * diffusion"
    if "correlation" in d.columns and d["correlation"].nunique() >= 2:
        formula = "correct ~ conflict * diffusion * correlation"
    d = d.sort_values("subject_id")
    return smf.gee(formula, groups="subject_id", data=d, family=sm.families.Gaussian(),
                   cov_struct=sm.cov_struct.Exchangeable()).fit()


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values, returned in the input order. NaN inputs stay NaN."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = q.size
    if m == 0:
        return out
    order = np.argsort(q)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * q[i])
        adj[i] = min(running, 1.0)
    out[ok] = adj
    return out
