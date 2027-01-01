"""Calibration and vote-consistency metrics."""
import numpy as np


def ece(p, y, n_bins=10):
    """Expected calibration error with equal-width bins over [0, 1]."""
    p = np.asarray(p, float).ravel()
    y = np.asarray(y, float).ravel()
    idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() / p.size * abs(p[m].mean() - y[m].mean())
    return float(total)


def vote_entropy(votes):
    """Shannon entropy in bits of each row of a (N, V) integer label matrix of repeated decisions."""
    v = np.asarray(votes, int)
    if v.ndim != 2:
        raise ValueError('votes must be a 2D array of shape (N, V)')
    n_classes = int(v.max()) + 1 if v.size else 1
    out = np.zeros(v.shape[0])
    for i, row in enumerate(v):
        counts = np.bincount(row, minlength=n_classes)
        p = counts[counts > 0] / row.size
        out[i] = -np.sum(p * np.log2(p))
    return out
