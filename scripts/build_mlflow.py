"""Build the CURATED MLflow store for the paper: only manifest rows with usable = yes (no pilots, cancelled or superseded runs).
  .venv/bin/python scripts/build_mlflow.py     then     .venv/bin/mlflow ui --backend-store-uri sqlite:///outputs/mlflow/paper.db
Experiment 1 `beyond-pixels-runs`: one MLflow run per (model, cell, seed) with params, metrics, tags (role, control or biased,
in_paper) and a plain-language description; artifacts = the run's summary.json and predictions.csv.
Experiment 2 `beyond-pixels-contrasts`: every paired-bootstrap contrast (difference in differences, CNN vs diffusion) with its
95% interval. Experiment 3 `beyond-pixels-index`: manifest, bootstrap summary and the run log as artifacts. Rebuilt from scratch each time."""
import csv, json, shutil
from pathlib import Path
import mlflow
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "outputs" / "mlflow"
shutil.rmtree(STORE, ignore_errors=True); STORE.mkdir(parents=True)
mlflow.set_tracking_uri(f"sqlite:///{STORE / 'paper.db'}")


def role(r):
    ctrl = r["scenario"] == "no_bias"
    kind = "matched no_bias control (same volumes, no bias)" if ctrl else "biased cell"
    if r["family"] == "cnn":
        p = r["protocol"]
        if p == "v1":
            return kind, "sensitivity: published CNN protocol (batch 2, raw intensities)", "cnn-v1"
        if p == "v2":
            return kind, "primary: CNN baseline v2 (batch 8, z-score, warm-up, early stopping)", "cnn-v2-base"
        return kind, f"arm {p.replace('v2-', '')}: regularised CNN (v2 plus dropout, light augmentation, EMA, label smoothing for arm all)", f"cnn-{p}"
    sel = "final EMA step 20000" if "final" in r["selection"] else r["selection"]
    return kind, f"primary: diffusion classifier, {sel}", "diffusion" + ("-aug" if "aug" in r["protocol"] else "")


def acc_split(r):
    pc = ROOT / r["pred_csv"] if r["pred_csv"] else None
    if not pc or not pc.exists():
        return {}
    d = pd.read_csv(pc)
    for col, val in (("split", "test"), ("image_set", "own"), ("noise_seed", 0)):  # legacy 11 Nov files lack some columns
        if col not in d.columns:
            d[col] = val
    if "bias_label" not in d.columns or ("correct" not in d.columns and r["family"] != "cnn"):
        return {}
    d = d[(d["split"] == "test") & (d["image_set"] == "own")]
    if r["family"] == "cnn":
        if "epoch_rule" in d.columns:
            d = d[d["epoch_rule"] == "best_matched_val"]
        d = d.assign(correct=(d["pred"] == d["class_label"]).astype(int))
    else:
        d = d[d["noise_seed"] == 0]
    al = d[d["class_label"] == d["bias_label"]]; co = d[d["class_label"] != d["bias_label"]]
    if not len(co):
        return {}
    return {"acc_aligned": al["correct"].mean(), "acc_conflicting": co["correct"].mean(), "n_test": len(d)}


def history(r):
    """Per-epoch (CNN, curves.json) or per-checkpoint (diffusion chain curve csv) values: {metric: [(step, value), ...]}.
    Test columns are skipped (descriptive only, never shown as a training metric)."""
    out = {}
    if r["family"] == "cnn":
        cj = ROOT / Path(r["summary_path"]).parent / "curves.json"
        if cj.exists():
            for h in json.load(open(cj))["history"]:
                for k, v in h.items():
                    if k != "epoch" and "test" not in k and isinstance(v, (int, float)):
                        out.setdefault(k, []).append((h["epoch"], v))
    else:
        parent = Path(r["summary_path"]).parent
        for q in (parent.parent, parent):
            if q.name.startswith("eval_"):
                cf = q.parent / f"curve_{q.name.replace('eval_', '')}.csv"
                if cf.exists():
                    c = pd.read_csv(cf)
                    for k in ("val_matched_acc", "val_denoise_loss_true_label"):
                        out[k] = list(zip(c["step"], c[k]))
    return out


def margin_figure(r):
    """Per-subject margin histogram of the primary checkpoint on the test set, aligned versus conflicting subjects."""
    pc = ROOT / r["pred_csv"] if r["pred_csv"] else None
    if not pc or not pc.exists():
        return None
    d = pd.read_csv(pc)
    need = ["bias_label", "class_label"] + (["logit_c0", "logit_c1"] if r["family"] == "cnn" else ["score_c0", "score_c1"])
    if any(c not in d.columns for c in need):  # legacy 11 Nov files hold only predictions
        return None
    if "split" in d.columns:
        d = d[d["split"] == "test"]
    if "image_set" in d.columns:
        d = d[d["image_set"] == "own"]
    if r["family"] == "cnn":
        if "epoch_rule" in d.columns:
            d = d[d["epoch_rule"] == "best_matched_val"]
        a = d[["logit_c0", "logit_c1"]].to_numpy()
    else:
        if "noise_seed" in d.columns:
            d = d[d["noise_seed"] == 0]
        a = -d[["score_c0", "score_c1"]].to_numpy()
    y = d["class_label"].to_numpy().astype(int)
    m = a[np.arange(len(y)), y] - a[np.arange(len(y)), 1 - y]
    m = m / m.std()
    al = d["class_label"].to_numpy() == d["bias_label"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.linspace(min(m.min(), -3), max(m.max(), 3), 40)
    ax.hist(m[al], bins, alpha=.6, label="aligned", color="#0072B2"); ax.hist(m[~al], bins, alpha=.6, label="conflicting", color="#D55E00")
    ax.axvline(0, color="k", lw=1); ax.set_xlabel("margin (true class minus other, z)"); ax.set_ylabel("subjects"); ax.legend(); ax.set_title("test margins", fontsize=10)
    fig.tight_layout()
    return fig


rows = [r for r in csv.DictReader(open(ROOT / "outputs" / "manifest.csv")) if r["usable"] == "yes"]
mlflow.set_experiment("beyond-pixels-runs")
for r in rows:
    kind, rl, grp = role(r)
    name = f"{grp} | {r['scenario']} {r['subset']} d{r['draw']} | seed {r['train_seed']}"
    note = (f"{rl}. {kind}. Scenario {r['scenario']}, training subset {r['subset']} (draw {r['draw']}), train seed {r['train_seed']}. "
            f"gap_points = accuracy on aligned test subjects minus accuracy on conflicting ones, in percentage points (about 0 = bias ignored); acc_*_pct are percentages on the 499 test subjects. "
            f"Checkpoint rule: {r['selection']}. Kaggle kernel {r['account_label']} `{r['kernel_slug']}`. Source folder: {r['summary_path']}.")
    with mlflow.start_run(run_name=name):
        mlflow.log_params({k: r[k] for k in ("family", "scenario", "subset", "draw", "protocol", "train_seed", "noise_seed", "n_train", "selection") if r[k] != ""})
        mlflow.log_params({"account": r["account_label"], "kernel": r["kernel_slug"], "manifest_run_id": r["run_id"]})
        m = {"acc_all": float(r["acc_all"]) if r["acc_all"] != "" else None, "gap": float(r["gap"]) if r["gap"] != "" else None}
        m.update(acc_split(r))
        mlflow.log_metrics({(k + "_pct" if k.startswith("acc") else "gap_points"): 100 * float(v) for k, v in m.items() if v is not None and k != "n_test"})
        if "n_test" in m:
            mlflow.log_metric("n_test", m["n_test"])
        mlflow.set_tags({"mlflow.note.content": note, "role": rl, "cell_kind": kind, "model_group": grp, "in_paper": "yes"})
        H = history(r)
        for k, pts in H.items():
            for stp, v in pts:
                mlflow.log_metric(("epoch_" if r["family"] == "cnn" else "ckpt_") + k, float(v), step=int(stp))
        if H:
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
            for k, pts in H.items():
                ax = axs[0] if "loss" in k else axs[1]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, label=k)
            for ax, t in zip(axs, ("loss", "accuracy")):
                ax.set_title(t, fontsize=10); ax.set_xlabel("epoch" if r["family"] == "cnn" else "step"); ax.legend(fontsize=7)
            fig.tight_layout(); mlflow.log_figure(fig, "training_traces.png"); plt.close(fig)
        fig = margin_figure(r)
        if fig is not None:
            mlflow.log_figure(fig, "margin_distribution.png"); plt.close(fig)
        for f in (r["summary_path"], r["pred_csv"]):
            if f and (ROOT / f).exists():
                mlflow.log_artifact(str(ROOT / f), artifact_path="run_files")

B = json.load(open(ROOT / "outputs" / "analysis" / "bootstrap_summary.json"))
mlflow.set_experiment("beyond-pixels-contrasts")
for sect in ("did", "family_diff"):
    for c in B.get(sect, []):
        with mlflow.start_run(run_name=c["label"][:120]):
            mlflow.log_params({k: str(c[k]) for k in ("minuend", "subtrahend", "subset", "draw", "single_seed", "matched_N") if k in c})
            mlflow.log_metrics({"diff_points": 100 * c["est"], "ci_lo": 100 * c["lo"], "ci_hi": 100 * c["hi"], "p": c["p"]})
            kind = ("difference in differences: biased-cell gap minus matched no_bias gap, same test subjects" if sect == "did"
                    else "difference of gaps CNN minus diffusion, same test subjects (negative = CNN has the smaller gap)")
            mlflow.set_tags({"mlflow.note.content": f"{kind}. Paired bootstrap over {B['n_test']} test subjects, {B['B']} resamples, 95% percentile interval, in accuracy points.", "type": sect})

mlflow.set_experiment("beyond-pixels-index")
with mlflow.start_run(run_name="paper index"):
    mlflow.set_tag("mlflow.note.content", "Index of the curated store: manifest of usable runs, paired-bootstrap summary. Only runs that enter the paper are in the other experiments.")
    for f in ("outputs/manifest.csv", "outputs/analysis/bootstrap_summary.md", "outputs/analysis/bootstrap_summary.json"):
        mlflow.log_artifact(str(ROOT / f), artifact_path="index")
print(f"{len(rows)} runs, {sum(len(B.get(s, [])) for s in ('did', 'family_diff'))} contrasts -> {STORE}/paper.db")
