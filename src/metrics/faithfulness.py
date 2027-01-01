"""Insertion, deletion and ROAD-style faithfulness scores.

score_fn is numpy-in, numpy-out: it takes a batch (B, *x.shape) and returns (B,) scores for the target class.
"""
import numpy as np


def _order(attr):
    return np.argsort(-np.asarray(attr, float).ravel(), kind='stable')


def _trapz(y, dx):
    return float(np.sum((y[1:] + y[:-1]) / 2) * dx)


def insertion_deletion_auc(score_fn, x, attr, fill, steps=20):
    """Returns (insertion_auc, deletion_auc) over the most-to-least relevant ordering."""
    x = np.asarray(x, float)
    shape = x.shape
    flat = x.ravel()
    fill_flat = np.broadcast_to(np.asarray(fill, float), shape).ravel()
    order = _order(attr)
    n = flat.size
    ks = np.round(np.linspace(0, 1, steps + 1) * n).astype(int)
    ins = np.repeat(fill_flat[None], steps + 1, axis=0)
    dele = np.repeat(flat[None], steps + 1, axis=0)
    for i, k in enumerate(ks):
        idx = order[:k]
        ins[i, idx] = flat[idx]
        dele[i, idx] = fill_flat[idx]
    ins_scores = np.asarray(score_fn(ins.reshape((steps + 1,) + shape)), float).ravel()
    del_scores = np.asarray(score_fn(dele.reshape((steps + 1,) + shape)), float).ravel()
    dx = 1.0 / steps
    return _trapz(ins_scores, dx), _trapz(del_scores, dx)


def road_score(score_fn, x, attr, fill_levels=(0.1, 0.3, 0.5)):
    """Mean score drop after replacing the top fraction of attributed elements with the mean of the rest.

    Mean-imputation variant of ROAD; higher means the attribution points at what the model uses.
    """
    x = np.asarray(x, float)
    shape = x.shape
    flat = x.ravel()
    order = _order(attr)
    n = flat.size
    base = float(np.asarray(score_fn(x[None]), float).ravel()[0])
    batch = []
    for p in fill_levels:
        k = int(round(p * n))
        masked = flat.copy()
        masked[order[:k]] = flat[order[k:]].mean() if k < n else 0.0
        batch.append(masked.reshape(shape))
    scores = np.asarray(score_fn(np.stack(batch)), float).ravel()
    return float(np.mean(base - scores))
