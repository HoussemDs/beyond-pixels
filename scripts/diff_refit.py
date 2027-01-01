"""Readout refit of the diffusion classifier with group labels (analysis-plan amendment 3 Dec, level 1a). Local CPU.

Features: per subject and noise pair, error under class 0 minus error under class 1 (64 values; the sign of their mean is
the plain prediction). Head: fit_dfr of kaggle/dfr_kernel.py, unchanged (natural VAL only, 5 half splits, L1 logistic,
C by worst-group accuracy on the other half), with the unbalanced control. Test own and twin images are scored once.
Noise seed 0 is primary; every noise seed is refitted on its own VAL errors. Final EMA step 20000 only.
Level 1b (512 spatial features) uses the same code on *_feat512.npz files: --level 1b.
Usage: .venv/bin/python scripts/diff_refit.py   Output: outputs/analysis/diff_refit/"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dfr", ROOT / "kaggle" / "dfr_kernel.py")
dfr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dfr)
SPL = {s: pd.read_csv(ROOT / "src" / "data" / "splits" / f"{s}.csv").set_index("filename") for s in ("val", "test")}


def manifest_runs():
    """One folder per trained diffusion model with VAL and TEST per-pair errors. Labels (draw, seed) come from the manifest."""
    m = pd.read_csv(ROOT / "outputs" / "manifest.csv")
    m = m[(m.family == "diffusion") & (m.kind == "eval") & (m.usable == "yes") & (m.protocol == "v1")]
    runs, missing = {}, []
    for _, r in m.iterrows():
        d = (ROOT / r.summary_path).parent
        if re.match(r"(selected_)?step\d+$", d.name) and d.name != "step20000":
            continue
        key = (r.scenario, r.subset, int(r.draw), int(r.train_seed))
        if (d / f"{r.scenario}_val_own_noise0.npz").exists() and (d / f"{r.scenario}_test_own_noise0.npz").exists():
            runs[key] = (d, r.run, r.gap)
        else:
            missing.append((key, r.run))
    return runs, sorted({k for k, _ in missing if k not in runs})


def load(d, scen, split, kind, ns, level):
    suffix = "" if level == "1a" else "_feat512"
    z = np.load(d / f"{scen}_{split}_{kind}_noise{ns}{suffix}.npz", allow_pickle=True)
    names = [str(n) for n in z["filenames"]]
    tab = SPL[split].loc[names]
    if level == "1a":
        feat = (z["err"][:, :, 0] - z["err"][:, :, 1]).astype(np.float64)  # positive = evidence for class 1
    else:
        feat = z["feat"].reshape(len(names), -1).astype(np.float64)
    margin = z["margin"].astype(np.float64) if level == "1b" else feat.mean(1)
    return {"names": names, "feat": feat, "margin": margin, "label": tab["class_label"].to_numpy(),
            "bias": tab["bias_label"].to_numpy()}


def block(own, twin, m_own, m_twin):
    y, b = own["label"], own["bias"]
    pred, aligned = (m_own > 0).astype(int), b == y
    ok = pred == y
    groups = [float(ok[(y == c) & (b == v)].mean()) for c in (0, 1) for v in (0, 1)]
    out = {"acc": 100 * ok.mean(), "acc_aligned": 100 * ok[aligned].mean(), "acc_conflicting": 100 * ok[~aligned].mean(),
           "gap": 100 * (ok[aligned].mean() - ok[~aligned].mean()), "worst_group": 100 * min(groups)}
    if twin is not None:
        s = b == 1  # subjects whose image carries the bias; the twin is the same subject without it
        sd = np.std(m_twin[s])
        ok_t = (m_twin > 0).astype(int) == y
        out.update({"gap_twin": 100 * (ok_t[aligned].mean() - ok_t[~aligned].mean()),
                    "twin_shift_z": float((m_own[s] - m_twin[s]).mean() / sd), "flip": 100 * float(((m_own[s] > 0) != (m_twin[s] > 0)).mean())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="1a", choices=["1a", "1b"])
    ap.add_argument("--root", default=None, help="level 1b: folder holding <key>/ directories written by the spatial kernel")
    a = ap.parse_args()
    out = ROOT / "outputs" / "analysis" / "diff_refit"
    out.mkdir(parents=True, exist_ok=True)
    runs, missing = manifest_runs()
    if a.level == "1b":
        runs = {}
        for p in Path(a.root).rglob("meta.json"):
            j = json.loads(p.read_text())
            runs[(j["scenario"], j["subset"], j["draw"], j["seed"])] = (p.parent, j["run"], j.get("gap"))
        missing = []
    rows, preds, check = [], [], []
    for key in sorted(runs):
        d, run, published = runs[key]
        scen, subset, draw, seed = key
        for ns in (0, 1, 2):
            if not (d / f"{scen}_val_own_noise{ns}{'' if a.level == '1a' else '_feat512'}.npz").exists():
                continue
            val = load(d, scen, "val", "own", ns, a.level)
            test = load(d, scen, "test", "own", ns, a.level)
            has_pair = (d / f"{scen}_test_paired_noise{ns}{'' if a.level == '1a' else '_feat512'}.npz").exists()
            twin = load(d, scen, "test", "paired", ns, a.level) if has_pair else None
            if twin is not None:
                assert twin["names"] == test["names"]
            assert not set(val["names"]) & set(test["names"])
            gid = 2 * val["label"] + (val["bias"] == val["label"]).astype(int)
            heads = {"plain": (test["margin"], None if twin is None else twin["margin"], [], [])}
            for head, bal in (("refit", True), ("refit_unbalanced", False)):
                fit = dfr.fit_dfr(val["feat"], val["label"], gid, balanced=bal)
                if fit is None:
                    rows.append(dict(scenario=scen, subset=subset, draw=draw, seed=seed, noise=ns, run=run, head=head, skipped=True))
                    continue
                coef, ic, mu, sd, chosen, ng = fit
                f = lambda s: ((s["feat"] - mu) / sd) @ coef + ic
                heads[head] = (f(test), None if twin is None else f(twin), chosen, ng)
            for head, (mo, mt, chosen, ng) in heads.items():
                blk = block(test, twin, mo, mt)
                rows.append(dict(scenario=scen, subset=subset, draw=draw, seed=seed, noise=ns, run=run, head=head, skipped=False,
                                 C_chosen=json.dumps(chosen), val_group_n=json.dumps(ng), **blk))
                for kind, m in (("own", mo), ("paired", mt)):
                    if m is None:
                        continue
                    preds += [(scen, subset, draw, seed, ns, head, kind, n, int(y), int(b), float(v), int(v > 0))
                              for n, y, b, v in zip(test["names"], test["label"], test["bias"], m)]
                if head == "plain" and ns == 0 and published is not None:
                    check.append((key, run, 100 * float(published), blk["gap"]))
    r = pd.DataFrame(rows)
    tag = a.level
    r.to_csv(out / f"refit_{tag}.csv", index=False)
    pd.DataFrame(preds, columns=["scenario", "subset", "draw", "seed", "noise", "head", "image_set", "filename", "class_label",
                                 "bias_label", "margin", "pred"]).to_csv(out / f"preds_{tag}.csv.gz", index=False)
    bad = [c for c in check if abs(c[2] - c[3]) > 0.02]
    print(f"runs {len(runs)}; plain-gap reproduction: {len(check) - len(bad)}/{len(check)} match the manifest")
    for c in bad:
        print("  MISMATCH", c)
    print("manifest models without VAL errors:", missing)
    s = r[(r.noise == 0) & (~r.skipped)].groupby(["scenario", "subset", "head"])[["gap", "acc", "worst_group", "twin_shift_z"]].mean()
    n = r[(r.noise == 0) & (~r.skipped)].groupby(["scenario", "subset", "head"]).size().rename("n")
    t = s.join(n).round(2)
    print(t.to_string())
    (out / f"summary_{tag}.txt").write_text(t.to_string() + "\n")


if __name__ == "__main__":
    main()
