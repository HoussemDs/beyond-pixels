"""Raw-volume CNN arms at near_bias r0.95 draw 0: test gap and accuracy under the three stored checkpoint rules
(matched-val primary, last epoch, natural-val loss). Reads only the stored summary.json of each seed (no model is run).
Output: outputs/analysis/cnn_arms/arms_three_rules.csv. Run: .venv/bin/python scripts/arm_rules_table.py"""
import csv, glob, json, re, collections
from pathlib import Path
R = Path(__file__).resolve().parents[1]
arms = collections.defaultdict(list)
for f in sorted(glob.glob(str(R / "outputs/kaggle/*/*/outputs/cnn_near_bias_v2*_r095_d0/seed*/summary.json"))):
    m = re.search(r"cnn_near_bias_v2(\w*)_r095_d0/seed(\d)", f)
    arm = m.group(1) or "base"
    if "cnn2stab-near" in f: arm = "stab_staleBN"
    if "cnn2all-near" in f: arm = "all_staleBN"
    if arm == "stabbn": arm = "stab"
    if arm == "allbn": arm = "all"
    res = json.load(open(f))["results"]
    arms[arm].append((int(m.group(2)), {k: (res[k + "/test/own"]["gap_aligned_minus_conflicting"] * 100, res[k + "/test/own"]["acc_all"] * 100) for k in ("best_matched_val", "last", "best_val_loss")}))
out = R / "outputs/analysis/cnn_arms/arms_three_rules.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["arm", "n", "rule", "per_seed_gap", "mean_gap", "mean_acc", "mean_gap_learned_only_acc_ge_60", "n_learned"])
    for a, v in sorted(arms.items()):
        v.sort()
        for k in ("best_matched_val", "last", "best_val_loss"):
            g = [x[1][k][0] for x in v]; ac = [x[1][k][1] for x in v]; gl = [x[1][k][0] for x in v if x[1][k][1] >= 60]
            w.writerow([a, len(v), k, " ".join(f"{x:+.1f}" for x in g), f"{sum(g)/len(g):+.1f}", f"{sum(ac)/len(ac):.1f}", f"{sum(gl)/len(gl):+.1f}" if gl else "", len(gl)])
print(out)
