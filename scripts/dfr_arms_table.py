"""CSV-level summary of DFR on the regularised-arm checkpoints (kernel dfr-arms, 16 checkpoints, near_bias r0.95 d0).
Per arm: mean and range over seeds of gap (points, own images), accuracy, paired-image gap, flip rate, for heads orig / dfr / refit_unbalanced.
No bootstrap here: this is a point-estimate table over seeds (n seeds per arm shown). Output: outputs/analysis/dfr_arms/dfr_arms_table.{csv,md}."""
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent
d = pd.read_csv(R / "outputs/kaggle/account-b/dfr-arms/dfr/dfr_results.csv")
assert (d.image_set != "skipped").all()
d = d.drop_duplicates(["model", "head", "image_set"])
rows = []
for (arm, head), g in d.groupby(["arm", "head"]):
    o = g[g.image_set == "own"]; p = g[g.image_set == "paired"]
    f = lambda s: f"{100*s.mean():+.1f} [{100*s.min():+.1f}, {100*s.max():+.1f}]"
    rows.append(dict(arm=arm, head=head, n_seeds=len(o), gap_own=f(o.gap_aligned_minus_conflicting),
                     acc_own=f"{100*o.acc_all.mean():.1f}", gap_paired=f(p.gap_aligned_minus_conflicting),
                     flip=f"{o.flip_own_vs_paired.mean():.3f}"))
t = pd.DataFrame(rows)
o = Path(R / "outputs/analysis/dfr_arms"); t.to_csv(o / "dfr_arms_table.csv", index=False)
(o / "dfr_arms_table.md").write_text(t.to_string(index=False)); print(t.to_string(index=False))
