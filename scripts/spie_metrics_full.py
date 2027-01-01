"""dTPR / dFPR (original-study metric, class 1 positive: rate in test subjects with the bias minus without it, own images) for
near_bias full: diffusion seeds 0 to 5 (final EMA step, noise seed 0) and CNN v2 base seeds 0 to 5 (matched-val epoch).
Reads prediction CSVs only. Writes outputs/analysis/diff_seeds/dtpr_dfpr_near_full.csv. Run: .venv/bin/python scripts/spie_metrics_full.py"""
import glob, numpy as np, pandas as pd
K = 'outputs/kaggle/'
D = {0: K+'account-a/evalx-near-full-s0/outputs/eval_near_bias/near_bias_test_predictions.csv',
     1: K+'account-a/evalx-near-full-s1/outputs/eval_near_bias/near_bias_test_predictions.csv',
     2: K+'account-a/diff-near-full-s23/outputs/eval_near_bias_full_d0_seed2/step20000/near_bias_test_predictions.csv',
     3: K+'account-a/diff-near-full-s23/outputs/eval_near_bias_full_d0_seed3/step20000/near_bias_test_predictions.csv',
     4: K+'account-a/diff-near-full-s45/outputs/eval_near_bias_full_d0_seed4/step20000/near_bias_test_predictions.csv',
     5: K+'account-a/diff-near-full-s45/outputs/eval_near_bias_full_d0_seed5/step20000/near_bias_test_predictions.csv'}
def rates(o):
    return (o[o.class_label == 1].pred == 1).mean() * 100, (o[o.class_label == 0].pred == 1).mean() * 100
rows = []
for s, p in D.items():
    d = pd.read_csv(p); o = d[(d.image_set == 'own') & (d.noise_seed == 0)]
    (t1, f1), (t0, f0) = rates(o[o.bias_label == 1]), rates(o[o.bias_label == 0]); rows.append(('diffusion', s, t1 - t0, f1 - f0))
for s in range(6):
    g = glob.glob(K + 'account-*/*/outputs/cnn_near_bias_v2_full/seed%d/predictions.csv' % s); assert len(g) == 1
    d = pd.read_csv(g[0]); d = d[(d.split == 'test') & (d.epoch_rule == 'best_matched_val') & (d.image_set == 'own')]
    (t1, f1), (t0, f0) = rates(d[d.bias_label == 1]), rates(d[d.bias_label == 0]); rows.append(('cnn', s, t1 - t0, f1 - f0))
r = pd.DataFrame(rows, columns=['family', 'seed', 'dTPR', 'dFPR'])
r.to_csv('outputs/analysis/diff_seeds/dtpr_dfpr_near_full.csv', index=False)
print(r.round(1).to_string(index=False)); print(r.groupby('family')[['dTPR', 'dFPR']].mean().round(2)); print(r[r.family=='cnn'].head(4)[['dTPR','dFPR']].mean().round(2)); print(r[r.family=='diffusion'].head(2)[['dTPR','dFPR']].mean().round(2))
