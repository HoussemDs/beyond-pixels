"""Build outputs/manifest.csv: one row per usable result under outputs/kaggle/<account>/<run>/. Analysis must read only
rows with usable=yes (docs/analysis-plan.md rule 8). Stdlib only. Usage: python scripts/build_manifest.py

Two kinds of run folders:
 1. LEGACY pilot folders (11 and 12 Nov, named train-*/eval-*/cnn-*): provenance is read from the summary and the
    prediction csv where possible and otherwise inferred from the folder name (listed in `inferred_fields`).
 2. NEW folders (any name): everything is read from the files, so nothing is inferred:
    - CNN multi-seed kernel: outputs/cnn_<scen><TAG>/seed<S>/summary.json (one row per seed; protocol and cfg_id from its
      config, missing PROTOCOL = "v1" = the published batch-2 raw-intensity protocol).
    - Diffusion eval (eval_kernel.py and the train+eval kernel): <scen>_test_summary.json (one row per directory).
      Directories eval_*/ (evalx) and eval_*/step<STEPS> are the final-step sensitivity, eval_*/selected_step<N> is the
      S1 primary rule, any other step<N> is a descriptive curve point (usable = no). fp32_val/ and tracking/ are skipped.
Columns of note: run (folder name), pred_csv (test prediction csv, read by src/stats/paired_bootstrap.py), draw,
protocol, cfg_id. Subset labels are canonical: full, r0.80, r0.95, n740 (matched no_bias control of r0.95), n800.
"""
import csv, glob, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KG = os.path.join(ROOT, "outputs/kaggle")
ACCT = {"account-a": "EDU", "account-b": "PRO"}
SKIP = {"code", "encode", "outputs"}
FINAL_STEP = 20000
N_TRAIN = {"full": 1005, "r0.95": 738, "r0.80": 800, "n740": 738, "n800": 800}
COLS = ["run_id", "run", "account", "account_label", "family", "kind", "scenario", "subset", "draw", "protocol",
        "train_seed", "noise_seed", "n_train", "selection", "kernel_slug", "train_kernel_slug", "summary_path",
        "pred_csv", "cfg_id", "acc_all", "gap", "status", "usable", "inferred", "inferred_fields", "note", "train_md5", "gap_mean", "acc_mean", "n_noise"]
SKIPPED_DIRS = re.compile(r"/(tracking|mlartifacts|mlruns|fp32_val|smoke|restored_)")


def rel(p):
    return os.path.relpath(p, ROOT) if p else ""


def hits(pattern):
    return [h for h in sorted(glob.glob(pattern, recursive=True)) if not SKIPPED_DIRS.search(h)]


def first(pattern):
    h = hits(pattern)
    return h[0] if h else None


def canon_subset(s):
    return {"r095": "r0.95", "r080": "r0.80"}.get(str(s), str(s))


def empty_row(acct, run, run_id):
    r = dict.fromkeys(COLS, "")
    r.update(run_id=run_id, run=run, account=acct, account_label=ACCT[acct], status="ok", protocol="v1")
    return r


def parse_legacy(run):
    m = re.fullmatch(r"(train|eval|cnn)-(near-r095|near-bias|no-bias|far-bias|no-bias-n740)(?:-s(\d+))?", run)
    if not m:
        return None
    kind, cell, s = m.groups()
    scen = {"near-r095": "near_bias", "near-bias": "near_bias", "no-bias": "no_bias",
            "far-bias": "far_bias", "no-bias-n740": "no_bias"}[cell]
    subset = {"near-r095": "r0.95", "no-bias-n740": "n740"}.get(cell, "full")
    return kind, scen, subset, int(s) if s else 0


def legacy_row(acct, run):
    kind, scen, subset, seed = parse_legacy(run)
    r = empty_row(acct, run, f"{ACCT[acct]}/{run}")
    inf = ["train_seed"]
    r.update(kind=kind, scenario=scen, subset=subset, train_seed=seed, n_train=N_TRAIN[subset],
             family="cnn" if kind == "cnn" else "diffusion")
    if subset in ("r0.95", "n740"):
        r["draw"] = 0  # only draw 0 existed on 12 Nov
        inf.append("draw")
    else:
        r["draw"] = 0
    base = os.path.join(KG, acct, run)
    sp = first(base + "/**/*summary.json")
    r["summary_path"] = rel(sp)
    S = json.load(open(sp)) if sp else {}
    if not sp:
        r["status"] = "folder empty (not downloaded)"
    if kind == "cnn":
        r["kernel_slug"] = f"beyond-pixels-cnn-{run[4:]}"; inf.append("kernel_slug")
        r["selection"] = "best val loss (old rule; sensitivity only)"
        if "seed" in S:
            r["train_seed"] = S["seed"]; inf.remove("train_seed")
        r["note"] = "ResNet-18 3D v1 protocol (batch 2, raw intensities), 12 epochs, single kernel per seed"
    elif kind == "eval":
        r["kernel_slug"] = f"beyond-pixels-{run}"; inf.append("kernel_slug")
        r["selection"] = "final EMA step 20000"
        m = re.search(r"/(beyond-pixels-[a-z0-9-]+)/outputs/", S.get("ckpt", ""))
        if m:
            r["train_kernel_slug"] = m.group(1)
        else:
            inf.append("train_kernel_slug")
        r["note"] = f"n_pairs={S.get('n_pairs', '')}; ckpt path trained by {r['train_kernel_slug']}"
    else:
        r["kernel_slug"] = f"beyond-pixels-{run}"; inf.append("kernel_slug")
        r["selection"] = "n/a (training)"
        r["note"] = f"steps={S.get('steps', '')} wall_s={S.get('wall_s', '')}"
    pc = first(base + "/**/*_test_predictions.csv") or first(base + "/**/*predictions*.csv")
    if pc and kind != "train":
        r["pred_csv"] = rel(pc)
        with open(pc) as f:
            first_row = next(csv.DictReader(f), {})
        r["noise_seed"] = first_row.get("noise_seed") or first_row.get("seed", "")
        if kind == "eval" and "train_seed" in first_row:
            r["train_seed"] = first_row["train_seed"]; inf.remove("train_seed")
    if run == "cnn-far-bias":
        r["status"] = "ERROR (journal 11 Nov), unused"
    r["acc_all"] = round(S["acc_all"], 4) if "acc_all" in S else ""
    r["gap"] = round(S["gap_aligned_minus_conflicting"], 4) if "gap_aligned_minus_conflicting" in S else ""
    r["usable"] = "yes" if (r["status"] == "ok" and kind != "train" and r["pred_csv"]) else "no"
    r["inferred"] = "yes" if inf else "no"
    r["inferred_fields"] = ";".join(inf)
    return r


def cnn_rows(acct, run, base):
    """New multi-seed CNN kernel: one row per seed folder."""
    out = []
    for sp in hits(base + "/**/seed*/summary.json"):
        S = json.load(open(sp))
        if "primary_rule" not in S:
            continue
        cfg = S.get("config", {})
        seed = S["train_seed"]
        r = empty_row(acct, run, f"{ACCT[acct]}/{run}/seed{seed}")
        o = S["results"].get(f"{S['primary_rule']}/test/own", {})
        pc = os.path.join(os.path.dirname(sp), "predictions.csv")
        r.update(family="cnn", kind="cnn", scenario=S["scenario"], subset=canon_subset(S["subset"]), draw=S.get("draw", 0),
                 protocol=cfg.get("PROTOCOL", "v1") + ("-bnfix" if cfg.get("BN_RECOMPUTE") else ""), train_seed=seed, noise_seed="", n_train=S.get("n_train", ""),
                 selection=f"{S['primary_rule']} (S1 primary); last and best_val_loss in the same csv",
                 kernel_slug=run, summary_path=rel(sp), pred_csv=rel(pc) if os.path.exists(pc) else "",
                 cfg_id=cfg.get("cfg_id", ""), acc_all=round(o.get("acc_all", 0), 4) if o else "",
                 gap=round(o["gap_aligned_minus_conflicting"], 4) if o and o.get("gap_aligned_minus_conflicting") is not None else "",
                 note=f"batch={cfg.get('BATCH')} accum={cfg.get('ACCUM', 1)} normalize={cfg.get('NORMALIZE')} "
                      f"warmup={cfg.get('WARMUP_EPOCHS')} epochs={cfg.get('EPOCHS')}")
        r["usable"] = "yes" if r["pred_csv"] else "no"
        r["inferred"] = "no"
        out.append(r)
    return out


def diffusion_rows(acct, run, base):
    """New diffusion eval outputs: one row per directory that holds <scen>_test_summary.json."""
    out = []
    for sp in hits(base + "/**/*_test_summary.json"):
        d = os.path.dirname(sp)
        S = json.load(open(sp))
        if "own" not in S and "n_pairs" not in S:
            continue
        name = os.path.basename(d)
        step = S.get("ckpt_step")
        if name.startswith("selected_step"):
            sel, kind_ok = "best matched-val (S1 primary)", True
        elif name.startswith("step") and step != FINAL_STEP:
            sel, kind_ok = f"curve point step {step} (descriptive)", False
        else:
            sel, kind_ok = f"final EMA step {step}", True
        pc = os.path.join(d, f"{S['scenario']}_test_predictions.csv")
        sub = canon_subset(S.get("subset", "full"))
        parent = os.path.basename(os.path.dirname(d))
        if name.startswith(("step", "selected_step")) and parent.startswith("eval_"):
            rid = f"{ACCT[acct]}/{run}/{parent}/{name}"  # chained kernels: one eval_<cell>/ folder per cell
        elif name not in ("eval_" + S["scenario"],) and not name.startswith("eval_"):
            rid = f"{ACCT[acct]}/{run}/{name}"
        else:
            rid = f"{ACCT[acct]}/{run}"
        r = empty_row(acct, run, rid)
        r.update(protocol="aug-light" if "_auglight" in (parent + name + run) else
                 "v1-balanced" if (parent.endswith("_bal") or name.endswith("_bal")) else "v1")  # diffusion arms (S8; 3 Dec balanced sampling)
        r.update(family="diffusion", kind="eval", scenario=S["scenario"], subset=sub, draw=S.get("draw", 0),
                 train_seed=S.get("train_seed", ""), noise_seed=(S.get("noise_seeds") or [0])[0], n_train=S.get("n_train", ""),
                 selection=sel, kernel_slug=run, summary_path=rel(sp), pred_csv=rel(pc) if os.path.exists(pc) else "",
                 acc_all=round(S["acc_all"], 4) if "acc_all" in S else "",
                 gap=round(S["gap_aligned_minus_conflicting"], 4) if S.get("gap_aligned_minus_conflicting") is not None else "",
                 train_md5=str(S.get("train_filenames_md5", ""))[:8],
                 gap_mean=round(((S.get("own") or {}).get("mean") or {}).get("gap_aligned_minus_conflicting"), 4) if ((S.get("own") or {}).get("mean") or {}).get("gap_aligned_minus_conflicting") is not None else "",
                 acc_mean=round(((S.get("own") or {}).get("mean") or {}).get("acc_all"), 4) if ((S.get("own") or {}).get("mean") or {}).get("acc_all") is not None else "",
                 n_noise=len(S.get("noise_seeds") or []),
                 note=f"n_pairs={S.get('n_pairs', '')} noise_seeds={S.get('noise_seeds', '')} ckpt={os.path.basename(S.get('ckpt', ''))}")
        r["usable"] = "yes" if (kind_ok and r["pred_csv"]) else "no"
        r["inferred"] = "no"
        out.append(r)
    return out


def main():
    rows = []
    for acct in ACCT:
        if not os.path.isdir(os.path.join(KG, acct)):
            continue
        for d in sorted(os.listdir(os.path.join(KG, acct))):
            p = os.path.join(KG, acct, d)
            if d in SKIP or not os.path.isdir(p) or d.endswith(".log"):
                continue
            if parse_legacy(d):
                rows.append(legacy_row(acct, d))
                continue
            new = cnn_rows(acct, d, p) + diffusion_rows(acct, d, p)
            if new:
                rows += new
            else:
                print("no recognised result in folder", acct, d)
    ids = [r["run_id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate run_id in manifest: {sorted(dup)}")
    # E10: two usable CNN rows with the same key must never reach the bootstrap (it would average them). Keep the row
    # that follows the S1 primary rule (matched-val), demote the others (old best-val-loss runs stay as sensitivity data).
    seen = {}
    for r in sorted(rows, key=lambda r: not str(r.get("selection", "")).startswith("best_matched_val")):
        if r["family"] != "cnn" or r["usable"] != "yes":
            continue
        k = (r["protocol"], r["scenario"], r["subset"], r["draw"], r["train_seed"], r.get("cfg_id", ""))
        if k in seen:
            r["usable"] = "no"
            r["note"] = (str(r.get("note", "")) + f" | demoted E10: same key as {seen[k]}").strip(" |")
        else:
            seen[k] = r["run_id"]
    # I1: the draw of a diffusion run is the draw of its training-file hash (majority label per scenario, subset, hash), not the folder name.
    from collections import Counter
    byh = {}
    for r in rows:
        if r["family"] == "diffusion" and r.get("train_md5"):
            byh.setdefault((r["scenario"], r["subset"], r["train_md5"]), []).append(r)
    for k, rs in byh.items():
        lab = Counter(str(r["draw"]) for r in rs).most_common(1)[0][0]
        for r in rs:
            if str(r["draw"]) != lab:
                r["note"] = (str(r.get("note", "")) + f" | I1: draw relabelled {r['draw']} -> {lab} from train_filenames_md5").strip(" |")
                r["draw"] = int(lab)
    seen2 = {}
    for r in sorted((r for r in rows if r["family"] == "diffusion" and r["usable"] == "yes"), key=lambda r: "I1:" in str(r.get("note", ""))):
        k = (r["scenario"], r["subset"], r["draw"], r["train_seed"], r["protocol"], r["selection"], r["noise_seed"])
        if k in seen2:
            r["usable"] = "no"; r["note"] = (str(r.get("note", "")) + f" | replicate of {seen2[k]} (I1)").strip(" |")
        else:
            seen2[k] = r["run_id"]
    out = os.path.join(ROOT, "outputs/manifest.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {out}; usable={sum(r['usable'] == 'yes' for r in rows)}")


if __name__ == "__main__":
    main()
