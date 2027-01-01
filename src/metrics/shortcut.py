"""Shortcut-reliance metrics on attribution maps, with bias region B and disease region D."""
import numpy as np
from scipy.stats import rankdata, spearmanr


def _regions(mask_B, mask_D):
    md = np.asarray(mask_D).ravel().astype(bool)
    mb = np.asarray(mask_B).ravel().astype(bool) & ~md
    return mb, md


def bias_attribution_ratio(attr, mask_B, mask_D):
    """Share of |attr| mass in B-only voxels versus B plus D; 0.5 means equal mass."""
    a = np.abs(np.asarray(attr, float).ravel())
    mb, md = _regions(mask_B, mask_D)
    mass_b = a[mb].sum()
    mass_d = a[md].sum()
    denom = mass_b + mass_d
    return float(mass_b / denom) if denom > 0 else float('nan')


def oscar_rank_profile(attr, mask_B, mask_D):
    """Mean rank percentile of |attr| inside B-only and D, and share of the top-|D| voxels lying in B."""
    a = np.abs(np.asarray(attr, float).ravel())
    mb, md = _regions(mask_B, mask_D)
    pct = rankdata(a) / a.size
    k = int(md.sum())
    if k == 0:
        top_b = float('nan')
    else:
        top_idx = np.argpartition(-a, k - 1)[:k]
        top_b = float(mb[top_idx].sum() / k)
    return {
        'rank_pct_B': float(pct[mb].mean()) if mb.any() else float('nan'),
        'rank_pct_D': float(pct[md].mean()) if md.any() else float('nan'),
        'top_D_share_in_B': top_b,
    }


def reliance_correlation(bar, delta_p):
    """Spearman rho and p between per-cell BAR values and reliance deltas."""
    rho, p = spearmanr(np.asarray(bar, float), np.asarray(delta_p, float))
    return float(rho), float(p)
