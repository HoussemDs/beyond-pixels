"""Group-balanced sampling (analysis-plan amendment, 3 Dec). Groups are class x bias label of the TRAINING rows only;
each of the four groups is drawn with equal probability, with replacement. Off by default everywhere."""
import csv
from collections import Counter

import torch


def group_weights(pairs):
    """pairs: one (class_label, bias_label) per training row. Returns float64 weights, 1 / size of the row's group."""
    pairs = [(int(c), int(b)) for c, b in pairs]
    count = Counter(pairs)
    if len(count) != 4:
        raise ValueError(f"group-balanced sampling needs all 4 class x bias groups, got {dict(count)}")
    print("balance groups (class, bias): " + str(sorted(count.items())), flush=True)
    return torch.tensor([1.0 / count[p] for p in pairs], dtype=torch.float64)


def pairs_from_csv(filenames, csv_path, labels=None):
    """(class, bias) of each filename from a split CSV; labels (the latent file's class labels) are cross-checked."""
    with open(csv_path) as fh:
        table = {r["filename"]: r for r in csv.DictReader(fh)}
    pairs = [(int(table[f]["class_label"]), int(table[f]["bias_label"])) for f in filenames]
    if labels is not None and [p[0] for p in pairs] != [int(v) for v in labels]:
        raise ValueError("class labels of the latent file and the split CSV differ")
    return pairs
