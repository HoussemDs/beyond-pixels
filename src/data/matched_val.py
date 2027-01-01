"""Matched validation set: the validation volumes subsampled to the same bias-label agreement as the
training set of the cell, so checkpoint selection carries no anti-shortcut information. The same function and the
same seed give the same volumes to the CNN and diffusion families. Order independent (sorted by filename first)."""

import numpy as np


def agreement(labels, bias):
    labels, bias = np.asarray(labels), np.asarray(bias)
    return float((labels == bias).mean())


def matched_val_names(names, labels, bias, train_agree, seed=0):
    """Sorted filenames of the matched validation subset. All of the scarcer group is kept, the other is subsampled."""
    names, labels, bias = np.asarray(list(names)), np.asarray(labels), np.asarray(bias)
    o = np.argsort(names, kind="stable")
    names, labels, bias = names[o], labels[o], bias[o]
    al, co = np.flatnonzero(labels == bias), np.flatnonzero(labels != bias)
    a, rng = float(train_agree), np.random.default_rng(seed)
    if a >= 1.0 or len(co) == 0:
        keep = al
    elif a <= 0.0 or len(al) == 0:
        keep = co
    elif len(al) / len(names) <= a:  # val less aligned than the train set: keep all aligned, drop conflicting
        n_c = min(len(co), int(round(len(al) * (1 - a) / a)))
        keep = np.concatenate([al, rng.choice(co, n_c, replace=False)])
    else:  # val more aligned than the train set: keep all conflicting, drop aligned
        n_a = min(len(al), int(round(len(co) * a / (1 - a))))
        keep = np.concatenate([co, rng.choice(al, n_a, replace=False)])
    return sorted(names[keep].tolist())
