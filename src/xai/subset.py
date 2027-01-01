"""Pre-declared XAI subject subset (numpy only, shared by the CNN and diffusion runners so both use the same subjects)."""
import numpy as np


def choose_subset(labels, bias, seed=0, n_limit=0):
    """All conflicting subjects (label != bias_label) plus the same number of aligned ones drawn with a fixed seed.
    Returns sorted indices into the test table. Chosen before any map existed, independent of every result."""
    labels, bias = np.asarray(labels), np.asarray(bias)
    conf, ali = np.where(labels != bias)[0], np.where(labels == bias)[0]
    rng = np.random.default_rng(seed)
    pick = np.sort(np.concatenate([conf, rng.choice(ali, size=min(len(conf), len(ali)), replace=False)]))
    return pick[:n_limit] if n_limit else pick
