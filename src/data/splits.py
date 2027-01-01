import json
import os

import numpy as np

SPLIT_KEYS = ("train", "val", "test_aligned", "test_conflicting", "test_balanced", "test_paired")
FRACTIONS = (0.7, 0.1, 0.2)


def _balanced_design(n_subjects, seed):
    # Fallback when no label manifest is supplied: each (label, bias) cell gets an equal share.
    rng = np.random.RandomState(seed)
    cell = np.arange(n_subjects) % 4
    rng.shuffle(cell)
    return cell // 2, cell % 2


def _stratified_partition(ids, strata, fractions, rng):
    parts = [[] for _ in fractions]
    for s in np.unique(strata):
        members = ids[strata == s].copy()
        rng.shuffle(members)
        start = 0
        for k, frac in enumerate(fractions):
            end = len(members) if k == len(fractions) - 1 else start + int(round(frac * len(members)))
            parts[k].extend(members[start:end].tolist())
            start = end
    return [sorted(p) for p in parts]


def make_splits(cell_id, seed, n_subjects, out_dir, labels=None, bias_labels=None):
    """Write {out_dir}/{cell_id}_seed{seed}.json with disjoint train/val/test subject lists.

    labels and bias_labels are optional length-n_subjects arrays; without them a balanced
    2x2 design is assumed. Subject ids are zero-padded strings of the subject index.
    """
    rng = np.random.RandomState(seed)
    ids = np.arange(n_subjects)
    if labels is None or bias_labels is None:
        labels, bias_labels = _balanced_design(n_subjects, seed)
    labels = np.asarray(labels, dtype=int)
    bias_labels = np.asarray(bias_labels, dtype=int)
    if len(labels) != n_subjects or len(bias_labels) != n_subjects:
        raise ValueError("labels and bias_labels must have length n_subjects")

    strata = labels * 2 + bias_labels
    train, val, test_pool = _stratified_partition(ids, strata, FRACTIONS, rng)

    test_ids = np.array(test_pool, dtype=int)
    test_strata = strata[test_ids]
    aligned = test_ids[(labels[test_ids] == bias_labels[test_ids])]
    conflicting = test_ids[(labels[test_ids] != bias_labels[test_ids])]

    per_stratum = [test_ids[test_strata == s] for s in range(4)]
    k = min(len(p) for p in per_stratum)
    balanced = []
    for p in per_stratum:
        pick = p.copy()
        rng.shuffle(pick)
        balanced.extend(pick[:k].tolist())
    balanced = sorted(balanced)

    splits = {
        "train": train,
        "val": val,
        "test_aligned": sorted(aligned.tolist()),
        "test_conflicting": sorted(conflicting.tolist()),
        "test_balanced": balanced,
        "test_paired": sorted(test_pool),
    }

    pool_sets = {"train": set(train), "val": set(val), "test": set(test_pool)}
    assert not (pool_sets["train"] & pool_sets["val"]), "train and val overlap"
    assert not (pool_sets["train"] & pool_sets["test"]), "train and test overlap"
    assert not (pool_sets["val"] & pool_sets["test"]), "val and test overlap"
    for key in ("test_aligned", "test_conflicting", "test_balanced", "test_paired"):
        assert set(splits[key]) <= pool_sets["test"], f"{key} leaks outside test pool"
    assert len(set(train) | set(val) | set(test_pool)) == n_subjects, "subjects dropped"

    fmt = lambda xs: [f"{int(i):04d}" for i in xs]
    payload = {key: fmt(splits[key]) for key in SPLIT_KEYS}

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{cell_id}_seed{seed}.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    return out_path
