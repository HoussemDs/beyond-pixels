"""Model and label randomization sanity checks for attribution methods (Adebayo et al. style)."""
import copy

import numpy as np
import torch
from scipy.stats import spearmanr


def map_similarity(a, b):
    """Spearman rho and p between two maps of equal shape."""
    rho, p = spearmanr(np.asarray(a, float).ravel(), np.asarray(b, float).ravel())
    return float(rho), float(p)


def _per_volume_rho(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.array([map_similarity(a[i], b[i])[0] for i in range(a.shape[0])])


def _cascade_randomize(model):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if hasattr(mod, 'reset_parameters'):
            mod.reset_parameters()
        else:
            for p in mod.parameters(recurse=False):
                torch.nn.init.normal_(p, std=0.02)
    return m


def parameter_randomization(explain_fn, model, x, seed=0):
    """explain_fn(model, x) -> maps. Returns mean per-volume Spearman rho and p-value of the trained vs randomized maps."""
    original = explain_fn(model, x)
    torch.manual_seed(seed)
    randomized = explain_fn(_cascade_randomize(model), x)
    rhos = _per_volume_rho(original, randomized)
    _, p = map_similarity(original, randomized)
    return {'rho_mean': float(np.nanmean(rhos)), 'p': p, 'rhos': rhos}


def label_randomization(explain_fn, train_fn, data, seed=0):
    """data = (x_train, y_train, x_eval). train_fn(x, y) -> model; explain_fn(model, x) -> maps.

    Compares maps from a model trained on true labels against one trained on permuted labels.
    """
    x_train, y_train, x_eval = data
    rng = np.random.default_rng(seed)
    y_perm = rng.permutation(np.asarray(y_train))
    real = explain_fn(train_fn(x_train, y_train), x_eval)
    shuffled = explain_fn(train_fn(x_train, y_perm), x_eval)
    rhos = _per_volume_rho(real, shuffled)
    return {'rho_mean': float(np.nanmean(rhos)), 'rhos': rhos}
