"""Diffusion seed analysis (22 Nov): near_bias full and far_bias full, seeds 0 to 3, final EMA step 20000,
noise seed 0 (the reporting convention); CNN v2 base for comparison (near 6 seeds, far 4 seeds).
Local CPU, reads only prediction CSVs and summary JSONs (no map bundles). Writes outputs/analysis/diff_seeds/.
Two-level bootstrap here is descriptive and local (B=5000, seed 20221122): one shared subject resample, seeds resampled
with replacement inside each family. It is NOT the Kaggle two-level kernel (PRO two-level-all2)."""
import json, glob, os, numpy as np, pandas as pd
from scipy import stats
K = 'outputs/kaggle/'
OUT = 'outputs/analysis/diff_seeds/'
os.makedirs(OUT, exist_ok=True)
D = {
 ('near', 0): K+'account-a/evalx-near-full-s0/outputs/eval_near_bias/near_bias_test_predictions.csv',
 ('near', 1): K+'account-a/evalx-near-full-s1/outputs/eval_near_bias/near_bias_test_predictions.csv',
 ('near', 2): K+'account-a/diff-near-full-s23/outputs/eval_near_bias_full_d0_seed2/step20000/near_bias_test_predictions.csv',
 ('near', 3): K+'account-a/diff-near-full-s23/outputs/eval_near_bias_full_d0_seed3/step20000/near_bias_test_predictions.csv',
 ('far', 0): K+'account-b/chain-far-r080d12/outputs/eval_far_bias_full_d0_seed0/step20000/far_bias_test_predictions.csv',
 ('far', 1): K+'account-b/chain-seed1-far-r080/outputs/eval_far_bias_full_d0_seed1/step20000/far_bias_test_predictions.csv',
 ('far', 2): K+'account-b/diff-far-full-s23/outputs/eval_far_bias_full_d0_seed2/step20000/far_bias_test_predictions.csv',
 ('far', 3): K+'account-b/diff-far-full-s23/outputs/eval_far_bias_full_d0_seed3/step20000/far_bias_test_predictions.csv',
 ('near', 4): K+'account-a/diff-near-full-s45/outputs/eval_near_bias_full_d0_seed4/step20000/near_bias_test_predictions.csv',
 ('near', 5): K+'account-a/diff-near-full-s45/outputs/eval_near_bias_full_d0_seed5/step20000/near_bias_test_predictions.csv',
 ('far', 4): K+'account-b/diff-far-full-s45/outputs/eval_far_bias_full_d0_seed4/step20000/far_bias_test_predictions.csv',
 ('far', 5): K+'account-b/diff-far-full-s45/outputs/eval_far_bias_full_d0_seed5/step20000/far_bias_test_predictions.csv'}
C = {}
for sc, pat in (('near', 'account-*/*/outputs/cnn_near_bias_v2_full/seed%d/predictions.csv'),
                ('far', 'account-*/*/outputs/cnn_far_bias_v2_full/seed%d/predictions.csv')):
    for s in range(6):
        g = glob.glob(K+pat % s)
        assert len(g) == 1, (sc, s, g)
        C[(sc, s)] = g[0]

def load_d(p):
    d = pd.read_csv(p)
    own = d[(d.image_set == 'own') & (d.noise_seed == 0)].set_index('filename').sort_index()
    pr = d[(d.image_set == 'paired') & (d.noise_seed == 0)].set_index('filename').sort_index()
    return own, pr
def load_c(p):
    d = pd.read_csv(p); d = d[(d.split == 'test') & (d.epoch_rule == 'best_matched_val')]
    own = d[d.image_set == 'own'].set_index('filename').sort_index()
    pr = d[d.image_set == 'paired_nobias'].set_index('filename').sort_index()
    own = own.assign(correct=(own.pred == own.class_label).astype(int), aligned=(own.class_label == own.bias_label).astype(int))
    return own, pr

rows, corr, aln, names = [], {}, None, None
for fam, M, ld in (('diffusion', D, load_d), ('cnn', C, load_c)):
    for (sc, s), p in sorted(M.items()):
        own, pr = ld(p)
        if names is None:
            names = own.index
        assert (own.index == names).all(), (fam, sc, s)
        a = own.aligned.values; c = own.correct.values.astype(float)
        b = own.bias_label.values == 1
        fl = np.nan
        if len(pr):
            ppred = pr.reindex(own.index).pred.values
            fl = (own.pred.values[b] != ppred[b]).mean()
        corr[(fam, sc, s)] = c; aln = a
        rows.append(dict(family=fam, cell=sc, seed=s, acc=c.mean(), acc_aligned=c[a == 1].mean(), acc_conflicting=c[a == 0].mean(),
                         gap=c[a == 1].mean()-c[a == 0].mean(), flip_rate_bias_subjects=fl))
per = pd.DataFrame(rows)

ex = []
for sc in ('near', 'far'):
    for s in range(6):
        sm = json.load(open(os.path.dirname(D[(sc, s)])+'/%s_bias_test_summary.json' % sc))
        r = dict(cell=sc, seed=s, gap_noise_mean=sm['own']['mean']['gap_aligned_minus_conflicting'], acc_noise_mean=sm['own']['mean']['acc_all'])
        if 'paired' in sm:
            r['paired_twin_gap_noise_mean'] = sm['paired']['mean']['gap_aligned_minus_conflicting']
        ex.append(r)
ex = pd.DataFrame(ex)
sel = {}
for f in glob.glob(K+'*/diff-*-full-s[2-5]*/outputs/selection_*_seed*.json'):
    j = json.load(open(f)); key = os.path.basename(f)[10:-5]
    sc = 'near' if 'near' in key else 'far'; s = int(key[-1])
    cv = pd.read_csv(os.path.dirname(f)+'/curve_%s.csv' % key)
    row = cv[cv.step == j['selected_step']].iloc[0]
    sel[(sc, s)] = (j['selected_step'], float(row.gap))
ex['selected_step'] = [sel.get((r.cell, r.seed), (np.nan, np.nan))[0] for r in ex.itertuples()]
ex['gap_selected'] = [sel.get((r.cell, r.seed), (np.nan, np.nan))[1] for r in ex.itertuples()]
tl = {}
for f in glob.glob(K+'*/diff-*-full-s[2-5]*/outputs/diffusion_*_full_d0_seed*/tracking/metrics.jsonl'):
    ms = [json.loads(l) for l in open(f)]
    L = np.array([m['train/loss'] for m in ms if m.get('event') == 'metric' and 'train/loss' in m])
    wall = [m['perf/wall_s'] for m in ms if 'perf/wall_s' in m][0]
    sc = 'near' if 'diffusion_near' in f else 'far'; s = int(f.split('seed')[-1].split('/')[0])
    tl[(sc, s)] = (wall/60, L[:5].mean(), L[-20:].mean(), bool(np.isfinite(L).all()))
for i, nm in enumerate(['train_min', 'loss_first5_logged', 'loss_last20_logged', 'loss_all_finite']):
    ex[nm] = [tl.get((r.cell, r.seed), (np.nan,)*4)[i] for r in ex.itertuples()]
per.to_csv(OUT+'per_run.csv', index=False); ex.to_csv(OUT+'diffusion_extras.csv', index=False)

rng = np.random.default_rng(20221122)
B = 5000; n = len(aln)
idx = rng.integers(0, n, size=(B, n))
def gap_of(c, ix):
    a = aln[ix]; cc = c[:, ix]
    return ((cc*a).sum(-1)/a.sum(-1) - (cc*(1-a)).sum(-1)/(1-a).sum(-1)).T
res, boot = [], {}
for sc in ('near', 'far'):
    for fam in ('diffusion', 'cnn'):
        ks = sorted(k for k in corr if k[0] == fam and k[1] == sc)
        c = np.stack([corr[k] for k in ks]); S = len(ks)
        sub_ = per[(per.family == fam) & (per.cell == sc)].sort_values('seed')
        gs = sub_.gap.values
        G = gap_of(c, idx)
        sub = G.mean(1)
        pick = rng.integers(0, S, size=(B, S))
        two = np.take_along_axis(G, pick, 1).mean(1)
        boot[(fam, sc)] = (sub, two)
        m, sd = gs.mean(), gs.std(ddof=1); t = stats.t.ppf(.975, S-1)
        res.append(dict(cell=sc, family=fam, n_seeds=S, mean_gap=100*m, sd_seeds=100*sd, min=100*gs.min(), max=100*gs.max(),
                        t95_seed_lo=100*(m-t*sd/np.sqrt(S)), t95_seed_hi=100*(m+t*sd/np.sqrt(S)),
                        subj_lo=100*np.percentile(sub, 2.5), subj_hi=100*np.percentile(sub, 97.5),
                        two_lo=100*np.percentile(two, 2.5), two_hi=100*np.percentile(two, 97.5),
                        mean_acc=100*sub_.acc.mean(), mean_flip=100*np.nanmean(sub_.flip_rate_bias_subjects)))
R = pd.DataFrame(res)
dres = []
for sc in ('near', 'far'):
    cs, ct = boot[('cnn', sc)]; ds, dt = boot[('diffusion', sc)]
    gc = per[(per.family == 'cnn') & (per.cell == sc)].gap.values; gd = per[(per.family == 'diffusion') & (per.cell == sc)].gap.values
    pt = gc.mean()-gd.mean()
    v1, v2 = gc.var(ddof=1)/len(gc), gd.var(ddof=1)/len(gd); se = np.sqrt(v1+v2)
    dfw = se**4/(v1**2/(len(gc)-1)+v2**2/(len(gd)-1)); tw = stats.t.ppf(.975, dfw)
    dres.append(dict(cell=sc, cnn_minus_diffusion=100*pt, subj_lo=100*np.percentile(cs-ds, 2.5), subj_hi=100*np.percentile(cs-ds, 97.5),
                     two_lo=100*np.percentile(ct-dt, 2.5), two_hi=100*np.percentile(ct-dt, 97.5),
                     welch_lo=100*(pt-tw*se), welch_hi=100*(pt+tw*se), welch_p=2*stats.t.sf(abs(pt/se), dfw)))
Dd = pd.DataFrame(dres)
R.to_csv(OUT+'pooled.csv', index=False); Dd.to_csv(OUT+'cnn_minus_diffusion.csv', index=False)
old = []
for sc in ('near', 'far'):
    g = per[(per.family == 'diffusion') & (per.cell == sc)].sort_values('seed').gap.values
    old.append(dict(cell=sc, mean_seeds01=100*g[:2].mean(), mean_seeds0123=100*g[:4].mean(), mean_seeds0to5=100*g.mean(), mean_seeds23=100*g[2:].mean()))
old = pd.DataFrame(old); old.to_csv(OUT+'old_vs_new.csv', index=False)
agree = {}
for sc in ('near', 'far'):
    P = [load_d(D[(sc, a)])[0].pred.values for a in range(6)]
    A = np.array([[(P[a] == P[b]).mean() for b in range(6)] for a in range(6)])
    pd.DataFrame(A).to_csv(OUT+'agreement_%s.csv' % sc, index=False); agree[sc] = A
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(per.round(4)); print(ex.round(4)); print(R.round(2)); print(Dd.round(3)); print(old.round(2))
for sc in agree: print(sc, agree[sc].round(3).tolist())
