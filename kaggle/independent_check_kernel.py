"""Kaggle CPU kernel: recompute headline numbers from raw per-subject predictions, without any project analysis code.
Local (tiny) packing: python kaggle/independent_check_kernel.py --pack   -> data/indcheck_inputs/pack.zip
Checks: (1) plain gaps per cell from raw scores/logits, (2) stored pred columns agree with the scores, (3) every run scores the
same test subjects with the same labels, (4) training-subset filenames never occur among val or test filenames,
(5) refit gaps per cell from the saved refit predictions (DFR, diffusion 64 and 512 features)."""
import glob
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def pack(root):
    root = Path(root)
    m = pd.read_csv(root / "outputs/manifest.csv")
    m = m[(m.usable == "yes") & (((m.family == "cnn") & m.protocol.isin(["v2", "v2-balanced"])) |
                                 ((m.family == "diffusion") & m.protocol.isin(["v1", "v1-balanced"]) & m.selection.str.startswith("final")))]
    files = set(m.pred_csv)
    files |= {str(Path(f).relative_to(root)) for pat in ("outputs/kaggle/*/dfr-cnn-rerun/**/dfr_test_predictions.csv",
                                                       "outputs/kaggle/*/dfr-far45/**/dfr_test_predictions.csv",
                                                       "outputs/kaggle/*/refit1b/preds_1b_w*.csv",
                                                       "outputs/analysis/diff_refit/preds_1a.csv.gz",
                                                       "data/latents_subsets/*_filenames.json",
                                                       "data/latents_nobias_subsets/*_filenames.json")
              for f in glob.glob(str(root / pat), recursive=True)}
    out = root / "data/indcheck_inputs"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / "pack.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(root / f, f)
        z.writestr("runs.csv", m.to_csv(index=False))
    print(len(files), "files packed")


def gap_of(d, margin):
    ok = (margin > 0).astype(int).to_numpy() == d.class_label.to_numpy()
    al = d.class_label.to_numpy() == d.bias_label.to_numpy()
    return 100 * (ok[al].mean() - ok[~al].mean()), 100 * ok.mean(), int(al.sum()), int((~al).sum())


def check(root, outdir):
    root = Path(root)
    lines, problems, skipped = [], [], []
    runs = pd.read_csv(root / "runs.csv")
    ref, evalnames, rows = {}, set(), []
    for _, r in runs.iterrows():
        p = pd.read_csv(root / r.pred_csv)
        if "filename" not in p:  # 12 Nov evaluation format without filenames; listed, not used
            skipped.append(r.run_id)
            continue
        evalnames |= set(p[p.split.isin(["val", "test"])].filename)
        p = p[(p.split == "test") & (p.image_set == "own")]
        if r.family == "cnn":
            p = p[p.epoch_rule == "best_matched_val"]
            margin = p.logit_c1 - p.logit_c0
        else:
            p = p[p.noise_seed == 0]
            margin = p.score_c0 - p.score_c1
        if p.filename.duplicated().any() or len(p) != 499:
            problems.append(f"{r.run_id}: {len(p)} test rows, {p.filename.duplicated().sum()} duplicates")
            continue
        if "pred" in p and (p.pred.astype(int) != (margin > 0).astype(int)).any():
            problems.append(f"{r.run_id}: stored pred differs from scores")
        # labels must be the same for a filename within a scenario
        for n, c, b in zip(p.filename, p.class_label, p.bias_label):
            if ref.setdefault((r.scenario, n), (c, b)) != (c, b):
                problems.append(f"{r.run_id}: label mismatch {n}")
                break
        g, a, na, nc = gap_of(p, margin)
        rows.append(dict(family=r.family, protocol=r.protocol, scenario=r.scenario, subset=r.subset, draw=r.draw,
                         seed=r.train_seed, gap=g, acc=a, n_aligned=na, n_conflicting=nc, run=r.run_id))
    t = pd.DataFrame(rows)
    key = ["family", "protocol", "scenario", "subset", "draw", "seed"]
    spread = t.groupby(key).gap.agg(lambda x: x.max() - x.min())
    lines.append(f"runs read {len(t)}; distinct trainings {len(spread)}; largest gap difference between repeated evaluations {spread.max():.2f}")
    u = t.groupby(key, as_index=False)[["gap", "acc"]].mean()
    cell = u.groupby(key[:4] + ["draw"])[["gap", "acc"]].mean().groupby(key[:4]).mean()
    cell["n_runs"] = u.groupby(key[:4]).size()
    lines += ["", "PLAIN AND BALANCED-TRAINING GAPS (draw means, then mean over draws)", cell.round(2).to_string()]

    tr = {}
    for f in glob.glob(str(root / "data/*/*_filenames.json")):
        names = set(json.loads(Path(f).read_text()))
        tr[Path(f).name] = len(names & evalnames)
    lines += ["", f"training-subset lists checked: {len(tr)}; filenames also present in val or test: {sum(tr.values())}"]

    parts = []
    for f in glob.glob(str(root / "outputs/kaggle/*/dfr-*/**/dfr_test_predictions.csv"), recursive=True):
        p = pd.read_csv(f)
        p = p[(p.image_set == "own") & p["head"].isin(["dfr", "refit_unbalanced"])]
        for k, d in p.groupby(["scenario", "subset", "draw", "seed", "head", "model"]):
            g, a, _, _ = gap_of(d, d.logit_diff)
            parts.append(("cnn", k[4], k[0], k[1], k[2], k[3], g, a))
    for f in glob.glob(str(root / "outputs/analysis/diff_refit/preds_1a.csv*")) + glob.glob(str(root / "outputs/kaggle/*/refit1b/preds_1b_w*.csv")):
        p = pd.read_csv(f)
        tag = "64" if "1a" in Path(f).name else "512"
        p = p[(p.noise == 0) & (p.image_set == "own") & (p["head"] != "plain")]
        for k, d in p.groupby(["scenario", "subset", "draw", "seed", "head"]):
            g, a, _, _ = gap_of(d, d.margin)
            parts.append(("diffusion" + tag, k[4], k[0], k[1], k[2], k[3], g, a))
    v = pd.DataFrame(parts, columns=["family", "head", "scenario", "subset", "draw", "seed", "gap", "acc"])
    k2 = ["family", "head", "scenario", "subset"]
    v = v.groupby(k2 + ["draw", "seed"], as_index=False)[["gap", "acc"]].mean()
    c2 = v.groupby(k2 + ["draw"])[["gap", "acc"]].mean().groupby(k2).mean()
    c2["n_runs"] = v.groupby(k2).size()
    lines += ["", "REFIT GAPS", c2.round(2).to_string()]
    lines += ["", f"PROBLEMS: {len(problems)}"] + problems
    lines += ["", f"skipped (old format without filenames): {len(skipped)}"] + skipped
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "independent_check.txt").write_text("\n".join(lines) + "\n")
    u.to_csv(outdir / "per_run.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    if "--pack" in sys.argv:
        pack(Path(__file__).resolve().parents[1])
    else:
        hits = glob.glob("/kaggle/input/**/runs.csv", recursive=True)
        if hits:  # dataset zip is unpacked by Kaggle
            check(Path(hits[0]).parent, "/kaggle/working/indcheck")
        else:
            z = glob.glob("/kaggle/input/**/pack.zip", recursive=True)[0]
            zipfile.ZipFile(z).extractall("/tmp/pack")
            check("/tmp/pack", "/kaggle/working/indcheck")
