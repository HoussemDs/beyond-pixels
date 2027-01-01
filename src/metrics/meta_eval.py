"""Meta-evaluation of explanation metrics against ground-truth reliance, with a subject-level cluster bootstrap."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from src.metrics.localization import auroc


def _stats(df, rel, metrics, cut):
    """Per-metric (Kendall tau across cells, AUROC of separating high-reliance cells) on one table."""
    merged = df.merge(rel, on='cell_id', how='inner')
    labels = (merged['reliance'] > cut).to_numpy()
    cell_means = merged.groupby('cell_id')[metrics].mean()
    cell_rel = rel.set_index('cell_id')['reliance'].reindex(cell_means.index).to_numpy()
    out = {}
    for m in metrics:
        if len(cell_means) < 2:
            tau = float('nan')
        else:
            tau = float(kendalltau(cell_means[m].to_numpy(), cell_rel)[0])
        out[m] = (tau, auroc(merged[m].to_numpy(), labels))
    return out


def meta_evaluate(metric_table, reliance, n_boot=1000, seed=0):
    """metric_table: columns subject_id, cell_id and one column per metric.
    reliance: columns cell_id, reliance. Returns per-metric kendall_tau, auroc and 95% bootstrap CIs.
    """
    metrics = [c for c in metric_table.columns if c not in ('subject_id', 'cell_id')]
    cut = float(reliance['reliance'].median())
    point = _stats(metric_table, reliance, metrics, cut)
    subjects = metric_table['subject_id'].unique()
    groups = {s: g for s, g in metric_table.groupby('subject_id')}
    rng = np.random.default_rng(seed)
    taus = {m: [] for m in metrics}
    aucs = {m: [] for m in metrics}
    for _ in range(n_boot):
        pick = rng.choice(subjects, size=subjects.size, replace=True)
        boot = pd.concat([groups[s] for s in pick], ignore_index=True)
        res = _stats(boot, reliance, metrics, cut)
        for m in metrics:
            taus[m].append(res[m][0])
            aucs[m].append(res[m][1])
    result = {}
    for m in metrics:
        t = np.asarray(taus[m], float)
        a = np.asarray(aucs[m], float)
        result[m] = {
            'kendall_tau': point[m][0],
            'tau_ci': tuple(float(v) for v in np.nanpercentile(t, [2.5, 97.5])),
            'auroc': point[m][1],
            'auroc_ci': tuple(float(v) for v in np.nanpercentile(a, [2.5, 97.5])),
        }
    return result
