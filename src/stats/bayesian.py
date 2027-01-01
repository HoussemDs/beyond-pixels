"""Conjugate normal Bayesian twin of the gap comparison, with ROPE, TOST and prior sensitivity."""
import numpy as np
import pandas as pd
from scipy import stats

SENSITIVITY_PRIOR_SDS = (0.05, 0.1, 0.2)


def _clean(x):
    x = np.asarray(x, dtype=float).ravel()
    return x[np.isfinite(x)]


def _estimate(gaps_diffusion, gaps_cnn, paired=None):
    """Return (diff_hat, se, n_d, n_c, df). Both families are scored on the SAME cells, so when the two arrays have the same
    length (one entry per cell) the PAIRED per-cell difference is used: cell-to-cell spread then cancels instead of
    inflating the standard error (before 14 Nov a Welch two-sample SE was used). paired=False forces the old
    two-sample estimate."""
    d = np.asarray(gaps_diffusion, dtype=float).ravel()
    c = np.asarray(gaps_cnn, dtype=float).ravel()
    if paired is None:
        paired = d.size == c.size and d.size > 1
    if paired:
        if d.size != c.size:
            raise ValueError("paired comparison needs one diffusion gap and one CNN gap per cell")
        ok = np.isfinite(d) & np.isfinite(c)
        x = (d - c)[ok]
        if x.size < 2:
            return None
        se = float(x.std(ddof=1) / np.sqrt(x.size))
        return float(x.mean()), max(se, 1e-12), int(x.size), int(x.size), int(x.size - 1)
    d, c = _clean(d), _clean(c)
    if d.size == 0 or c.size == 0:
        return None
    var_d = d.var(ddof=1) if d.size > 1 else np.nan
    var_c = c.var(ddof=1) if c.size > 1 else np.nan
    known = [v for v in (var_d, var_c) if np.isfinite(v)]
    if not known:
        return None
    fill = float(np.mean(known))
    var_d = var_d if np.isfinite(var_d) else fill
    var_c = var_c if np.isfinite(var_c) else fill
    se = float(np.sqrt(var_d / d.size + var_c / c.size))
    df = max(1, min(d.size, c.size) - 1)  # conservative Welch-style degrees of freedom
    return float(d.mean() - c.mean()), max(se, 1e-12), d.size, c.size, df


def _row(est, prior_sd, rope):
    """With few cells the sampling distribution is Student-t, not normal: the standard error is widened by
    t(0.975, df) / z(0.975) so the posterior 95% interval matches the t interval, and the TOST uses t tails."""
    diff_hat, se_raw, n_d, n_c, df = est
    se = se_raw * float(stats.t.ppf(0.975, df) / stats.norm.ppf(0.975))
    prior_prec = 1.0 / prior_sd ** 2
    data_prec = 1.0 / se ** 2
    post_var = 1.0 / (prior_prec + data_prec)
    post_sd = float(np.sqrt(post_var))
    post_mean = float(post_var * data_prec * diff_hat)
    post = stats.norm(post_mean, post_sd)
    p_rope = float(post.cdf(rope) - post.cdf(-rope))
    p_lower = stats.t.sf((diff_hat + rope) / se_raw, df)  # H0: diff <= -rope
    p_upper = stats.t.cdf((diff_hat - rope) / se_raw, df)  # H0: diff >= +rope
    return {
        "prior_sd": prior_sd,
        "diff_hat": diff_hat,
        "se": se_raw,
        "se_t_widened": se,
        "df": df,
        "post_mean": post_mean,
        "post_sd": post_sd,
        "p_diffusion_smaller": float(post.cdf(0.0)),
        "p_rope": p_rope,
        "tost_p": float(max(p_lower, p_upper)),
        "n_diffusion": n_d,
        "n_cnn": n_c,
    }


def _empty_row(prior_sd):
    keys = ["diff_hat", "se", "se_t_widened", "df", "post_mean", "post_sd", "p_diffusion_smaller", "p_rope", "tost_p",
            "n_diffusion", "n_cnn"]
    row = {"prior_sd": prior_sd}
    row.update({k: np.nan for k in keys})
    return row


def bayesian_gap_model(gaps_diffusion, gaps_cnn, rope=0.02, prior_sd=0.1, paired=None):
    """Posterior on the diffusion-minus-CNN gap difference under a N(0, prior_sd^2) prior.

    Returns the primary row at prior_sd and a sensitivity table over SENSITIVITY_PRIOR_SDS.
    Inputs are per-cell gap estimates in accuracy units, one entry per cell and family in the same cell order: the
    comparison is then PAIRED per cell (paired=None auto-detects equal lengths). Not per-seed: seeds are not cells.
    """
    est = _estimate(gaps_diffusion, gaps_cnn, paired)
    if est is None:
        return {"primary": _empty_row(prior_sd),
                "sensitivity": pd.DataFrame([_empty_row(s) for s in SENSITIVITY_PRIOR_SDS])}
    primary = _row(est, prior_sd, rope)
    sensitivity = pd.DataFrame([_row(est, s, rope) for s in SENSITIVITY_PRIOR_SDS])
    return {"primary": primary, "sensitivity": sensitivity}
