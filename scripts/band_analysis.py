"""RQ5 noise-band analysis and RQ8 band re-weighting on saved per-pair errors (CPU only). Rules: docs/analysis-plan.md,
amendment 16 Nov (declared before this was run). Usage: .venv/bin/python scripts/band_analysis.py"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "analysis"
SPL = {s: pd.read_csv(ROOT / "src" / "data" / "splits" / f"{s}.csv").set_index("filename") for s in ("val", "test")}
NB = 4
SUBSETS = [c for r in range(1, NB + 1) for c in itertools.combinations(range(NB), r)]
rng = np.random.default_rng(0)


def load(d, scen, split, kind):
    z = np.load(d / f"{scen}_{split}_{kind}_noise0.npz", allow_pickle=True)
    names = [str(n) for n in z["filenames"]]
    t = z["t"]
    err = z["err"]
    sc = err[:, :, 0] - err[:, :, 1]  # positive = evidence for class 1
    tab = SPL[split].loc[names]
    return sc, t, tab["class_label"].to_numpy(), tab["bias_label"].to_numpy()


def groups(t):
    return np.array_split(np.argsort(t), NB)


def acc_groups(pred, y, b):
    al = y == b
    ok = pred == y
    return ok.mean() * 100, ok[al].mean() * 100, ok[~al].mean() * 100


def boot_delta(ok_a, ok_b, al, n=2000):
    """paired bootstrap of gap_b - gap_a (gap = aligned acc - conflicting acc), subjects resampled."""
    N = len(ok_a)
    ds = []
    for _ in range(n):
        i = rng.integers(0, N, N)
        a, o1, o2, al_i = al[i], ok_a[i], ok_b[i], al[i]
        ds.append(((o2[al_i].mean() - o2[~al_i].mean()) - (o1[al_i].mean() - o1[~al_i].mean())) * 100)
    return np.percentile(ds, [2.5, 97.5])


rows_band, rows_rw = [], []
m = pd.read_csv(ROOT / "outputs" / "manifest.csv")
m = m[(m.family == "diffusion") & (m.usable == "yes")]
seen = set()
for _, r in m.iterrows():
    d = ROOT / Path(r.pred_csv).parent
    rid = str(r.run_id)
    if "selected_step" in rid or "v2chk" in rid or not (d / f"{r.scenario}_test_own_noise0.npz").exists():
        continue
    if not (d / f"{r.scenario}_val_own_noise0.npz").exists():
        continue
    key = (r.scenario, r.subset, r.draw, r.train_seed, r.protocol)
    if key in seen:
        continue
    seen.add(key)
    sc_o, t, y, b = load(d, r.scenario, "test", "own")
    sc_p, _, _, _ = load(d, r.scenario, "test", "paired")
    sv_o, tv, yv, bv = load(d, r.scenario, "val", "own")
    G = groups(t)
    cell = f"{r.scenario} {r.subset} d{r.draw} s{r.train_seed} {r.protocol}"
    changed = b == 1
    for bi, g in enumerate(G + [np.arange(len(t))]):
        so, sp = sc_o[:, g].mean(1), sc_p[:, g].mean(1)
        a_all, a_al, a_co = acc_groups((so > 0).astype(int), y, b)
        p_all, p_al, p_co = acc_groups((sp > 0).astype(int), y, b)
        sd = sp.std() + 1e-12
        rows_band.append({"cell": cell, "band": "all" if bi == NB else bi, "t_lo": float(t[g].min()), "t_hi": float(t[g].max()),
                          "acc": a_all, "aligned": a_al, "conflicting": a_co, "gap": a_al - a_co,
                          "paired_gap": p_al - p_co, "reliance_shift_sd": float((so - sp)[changed].mean() / sd)})
    ok_all = ((sc_o.mean(1) > 0).astype(int) == y)
    # re-weighting: choose on val, apply to test
    best, best_v = None, -1
    for S in SUBSETS:
        g = np.concatenate([groups(tv)[i] for i in S])
        pv = (sv_o[:, g].mean(1) > 0).astype(int)
        _, a1, a2 = acc_groups(pv, yv, bv)
        w = min(a1, a2)
        if w > best_v + 1e-9 or (abs(w - best_v) < 1e-9 and len(S) > len(best)):
            best, best_v = S, w
    g = np.concatenate([G[i] for i in best])
    ps = (sc_o[:, g].mean(1) > 0).astype(int)
    ok_s = ps == y
    al = y == b
    lo, hi = boot_delta(ok_all, ok_s, al)
    a0 = acc_groups((sc_o.mean(1) > 0).astype(int), y, b)
    a1 = acc_groups(ps, y, b)
    rows_rw.append({"cell": cell, "chosen_bands": "".join(map(str, best)), "val_worstgroup": best_v,
                    "acc_all": a0[0], "gap_all": a0[1] - a0[2], "acc_sel": a1[0], "gap_sel": a1[1] - a1[2],
                    "d_gap": (a1[1] - a1[2]) - (a0[1] - a0[2]), "d_gap_lo": lo, "d_gap_hi": hi})
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows_band).round(2).to_csv(OUT / "band_analysis.csv", index=False)
pd.DataFrame(rows_rw).round(2).to_csv(OUT / "band_reweighting.csv", index=False)
bd, rw = pd.DataFrame(rows_band).round(1), pd.DataFrame(rows_rw).round(1)
with open(OUT / "band_analysis.md", "w") as f:
    f.write("# RQ5 bands and RQ8 re-weighting (diffusion, test, noise seed 0; rules: analysis-plan amendment 16 Nov)\n\n")
    f.write("## Per band (0 = lowest noise)\n\n" + "```\n" + bd.to_string(index=False) + "\n```" + "\n\n## Re-weighting chosen on val\n\n" + "```\n" + rw.to_string(index=False) + "\n```" + "\n")
print(len(seen), "runs")
print(rw.to_string(index=False))
