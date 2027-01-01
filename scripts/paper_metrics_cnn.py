"""Paper-style dTPR / dFPR for CNN runs from predictions.csv (test split, matched-val rule, own images).
dTPR = TPR(bias_label=1) - TPR(bias_label=0) among class 1; dFPR likewise among class 0 (class 1 positive).
Also TPR/FPR of the bias group on own vs paired no_bias images. Usage: python scripts/paper_metrics_cnn.py DIR [DIR ...]"""
import glob, sys
import numpy as np, pandas as pd

def rates(d):
    pos, neg = d[d.class_label == 1], d[d.class_label == 0]
    return (pos.pred == 1).mean() * 100, (neg.pred == 1).mean() * 100

def one(path):
    p = pd.read_csv(path)
    p = p[(p.split == "test") & (p.epoch_rule == "best_matched_val")]
    own, pair = p[p.image_set == "own"], p[p.image_set == "paired_nobias"]
    b1, b0 = own[own.bias_label == 1], own[own.bias_label == 0]
    (t1, f1), (t0, f0) = rates(b1), rates(b0)
    tp, fp = rates(pair[pair.bias_label == 1])
    return dict(dTPR=t1 - t0, dFPR=f1 - f0, TPR_own=t1, TPR_nobias_img=tp, FPR_own=f1, FPR_nobias_img=fp, n=len(own))

for pat in sys.argv[1:]:
    fs = sorted(glob.glob(pat + "/seed*/predictions.csv"))
    r = pd.DataFrame([one(f) for f in fs])
    print(pat.split("/")[-1], "runs", len(fs)); print(r.round(1).to_string(index=False)); print("mean", r.mean().round(1).to_dict())
