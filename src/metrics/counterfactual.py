"""Targeted counterfactual metrics: where a counterfactual edit lands relative to D and B."""
import numpy as np


def tea(cf, paired, mask_D, mask_B, validity_fn):
    """Returns a dict with the following keys, computed on |cf - paired|.

    effectiveness: share of edit mass inside D (higher is better).
    amplification: mean edit inside B-only divided by mean edit inside D (lower is better).
    error_in_D / error_in_B: mean edit magnitude inside D and inside B-only.
    validity: validity_fn(cf) as float.
    """
    diff = np.abs(np.asarray(cf, float) - np.asarray(paired, float))
    md = np.asarray(mask_D).astype(bool)
    mb = np.asarray(mask_B).astype(bool) & ~md
    total = diff.sum()
    mean_d = float(diff[md].mean()) if md.any() else float('nan')
    mean_b = float(diff[mb].mean()) if mb.any() else float('nan')
    effectiveness = float(diff[md].sum() / total) if total > 0 else float('nan')
    amplification = mean_b / mean_d if mean_d and mean_d > 0 else float('nan')
    return {
        'effectiveness': effectiveness,
        'amplification': amplification,
        'error_in_D': mean_d,
        'error_in_B': mean_b,
        'validity': float(validity_fn(cf)),
    }
