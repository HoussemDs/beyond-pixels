"""Localization metrics comparing an attribution map against a disease mask."""
import numpy as np
from scipy.stats import rankdata


def auroc(scores, labels):
    """Mann-Whitney AUROC; nan when only one class is present."""
    s = np.asarray(scores, float).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores, labels):
    s = np.asarray(scores, float).ravel()
    y = np.asarray(labels).ravel().astype(float)
    n_pos = y.sum()
    if n_pos == 0:
        return float('nan')
    order = np.argsort(-s, kind='mergesort')
    ys = y[order]
    precision = np.cumsum(ys) / np.arange(1, ys.size + 1)
    return float((precision * ys).sum() / n_pos)


def localization_metrics(attr, mask_D):
    """Returns auroc, relevance_mass_accuracy, top_k_intersection, pointing_game, average_precision.

    Relevance mass and pointing use the positive part of attr; AUROC, AP and top-k use raw values.
    """
    a = np.asarray(attr, float).ravel()
    m = np.asarray(mask_D).ravel().astype(bool)
    k = int(m.sum())
    pos = np.clip(a, 0, None)
    total_pos = pos.sum()
    if k == 0 or k == m.size:
        return {'auroc': float('nan'), 'relevance_mass_accuracy': float('nan'),
                'top_k_intersection': float('nan'), 'pointing_game': float('nan'),
                'average_precision': float('nan')}
    rma = float(pos[m].sum() / total_pos) if total_pos > 0 else float('nan')
    top_idx = np.argpartition(-a, k - 1)[:k]
    top_k = float(m[top_idx].sum() / k)
    pointing = float(m[int(np.argmax(pos))])
    return {
        'auroc': auroc(a, m),
        'relevance_mass_accuracy': rma,
        'top_k_intersection': top_k,
        'pointing_game': pointing,
        'average_precision': average_precision(a, m),
    }
