"""Deep Feature Reweighting (Kirichenko, Izmailov, Wilson, ICLR 2023, arXiv 2204.02937) on the EXISTING CNN checkpoints.

Question: is the large CNN-vs-diffusion gap just missing debiasing? Take a trained 3D ResNet-18, freeze it, extract the
penultimate (512-d) features, refit ONLY the last layer on a group-balanced subset of the natural VALIDATION split
(groups = class x bias-aligned), then score the TEST split (own images and subject-paired no-bias twins) with the new head.
Nothing is fitted or selected on the test split, the conflicting or the counterfactual sets (never tune on them).
Group labels come from val only, as in the DFR paper (DFR_Val). CNN only, never the diffusion classifier.

Inputs: code dataset (src/, kaggle/cnn_multiseed_kernel.py, simba_files.json) and the checkpoint dataset (CKPT_DIR/models.json
plus the .pt files, built by scripts/pack_dfr_ckpts.py). Two worker processes, one per GPU, models split by index.
Protocol (fixed before looking at results): features of the checkpoint 'bestmatched' rule; 5 random half-splits of val;
half A balanced to its smallest group trains an L1 logistic head on standardised features; half B picks C from
{1, .7, .3, .1, .07, .03, .01} by WORST-GROUP accuracy; final head = mean of the 5 heads (coef and intercept, in the
standardised space of the pooled val features); one number per model, no further tuning.
Setting SMOKE to True runs the whole pipeline on a CPU kernel with random weights and 8 fake subjects per split (free).
"""
import csv, glob, importlib.util, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

SMOKE = False  # PLACEHOLDER
CKPT_DIR = ""  # PLACEHOLDER: /kaggle/input/<ckpt dataset>/ ; "" = find models.json under /kaggle/input
MODEL_FILTER = ""  # PLACEHOLDER: comma list of substrings of the model id; "" = all models
WORK = Path("/kaggle/working/dfr")
C_GRID = [1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01]
N_SPLITS = 5
MIN_GROUP = 20  # below this many val subjects in the smallest group of half A the model is reported as 'skipped'


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_k(code_root):
    spec = importlib.util.spec_from_file_location("cnnk", Path(code_root) / "kaggle" / "cnn_multiseed_kernel.py")
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    return k


def tables_for(k, root):
    if SMOKE:
        return {s: [{"filename": f"subj_{s}_{i}.nii.gz", "class_label": i % 2, "bias_label": (i // 2) % 2} for i in range(48)]
                for s in ("train", "val", "test")}
    return {s: k.read_table(root / "src" / "data" / "splits" / f"{s}.csv") for s in ("train", "val", "test")}


def features(k, models, device, cell, split):
    """One pass over a laid-out split; returns {key: dict(filename, label, bias, feat (n,512), logits (n,2))}."""
    import torch
    from torch.utils.data import DataLoader
    from src.data.dataset import SimBADataset
    from src.training.train_cnn import prep

    ds = SimBADataset(str(k.DATA), cell, split, normalize=k.NORMALIZE, with_filename=True, classifier_only=True)
    cap = {}
    hooks = [m.fc.register_forward_pre_hook(lambda mod, inp, key=key: cap.__setitem__(key, inp[0].detach().float().cpu().numpy()))
             for key, m in models.items()]
    fn, lab, bias, ft, lg = [], [], [], {x: [] for x in models}, {x: [] for x in models}
    amp = device.type == "cuda"
    t0 = time.time()
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=max(1, k.BATCH // max(1, k.ACCUM)), shuffle=False, num_workers=0 if SMOKE else k.WORKERS):
            x = prep(b["image"], device, False)
            for key, m in models.items():
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    out = m(x).float().cpu().numpy()
                ft[key].append(cap[key]); lg[key].append(out)
            fn += list(b["filename"]); lab += b["label"].tolist(); bias += b["bias_label"].tolist()
    for h in hooks:
        h.remove()
    log(f"features {cell}/{split}: {len(fn)} volumes x {len(models)} models in {time.time() - t0:.0f}s")
    return {key: {"filename": fn, "label": np.array(lab), "bias": np.array(bias),
                  "feat": np.concatenate(ft[key]).astype(np.float32), "logits": np.concatenate(lg[key]).astype(np.float32)}
            for key in models}


def group_ids(d):
    return 2 * d["label"] + (d["bias"] == d["label"]).astype(int)  # 0..3 = class x aligned


def fit_dfr(Fv, yv, gv, seed0=0, balanced=True):
    """DFR_Val: returns (coef, intercept, mean, std, chosen Cs, n_per_group) or None when a group is too small."""
    from sklearn.linear_model import LogisticRegression

    mu, sd = Fv.mean(0), Fv.std(0) + 1e-6
    Z = (Fv - mu) / sd
    coefs, ints, chosen = [], [], []
    for s in range(N_SPLITS):
        rng = np.random.RandomState(seed0 + s)
        idx = rng.permutation(len(Z))
        A, B = idx[: len(idx) // 2], idx[len(idx) // 2:]
        cnt = [int((gv[A] == g).sum()) for g in range(4)]
        n_min = min(cnt)
        if n_min < (1 if SMOKE else MIN_GROUP):
            return None
        if balanced:
            sel = np.concatenate([rng.choice(A[gv[A] == g], n_min, replace=False) for g in range(4)])
        else:  # ablation: same number of training subjects, drawn at random (natural group mix, no balancing)
            sel = rng.choice(A, 4 * n_min, replace=False)
        best = None
        for C in C_GRID:
            clf = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=200).fit(Z[sel], yv[sel])
            pred = clf.predict(Z[B])
            wg = min(float((pred[gv[B] == g] == yv[B][gv[B] == g]).mean()) for g in range(4) if (gv[B] == g).any())
            if best is None or wg > best[0]:
                best = (wg, C, clf)
        coefs.append(best[2].coef_[0]); ints.append(best[2].intercept_[0]); chosen.append(best[1])
    return np.mean(coefs, 0), float(np.mean(ints)), mu, sd, chosen, [int(x) for x in np.bincount(gv, minlength=4)]


def head_block(k, d, logits):
    dd = {"label": d["label"], "bias": d["bias"], "logits": logits}
    return k.acc_block(dd)


def worker(wid, nworkers):
    import torch

    cfg = json.loads(os.environ["DFR_CFG"])
    root = Path(cfg["root"])
    k = load_k(root)
    k.SMOKE = SMOKE
    sys.path.insert(0, str(root))
    models_meta = json.load(open(cfg["models_json"]))["models"]
    mine = [m for i, m in enumerate(models_meta) if i % nworkers == wid]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = WORK / f"w{wid}"
    out.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    for scen in sorted({m["scenario"] for m in mine}):
        ms = [m for m in mine if m["scenario"] == scen]
        k.DATA = Path(cfg["data_root"]) / scen
        k.PAIRED = "paired_nobias"
        models = {}
        for m in ms:
            k.DROPOUT = 0.3 if m.get("arm") in ("augdrop", "dropstab", "dropout", "allbn") else 0.0  # dropout arms have fc.1.* keys
            mod, _ = k.load_model(Path(cfg["ckpt_root"]) / m["file"], device)
            models[m["id"]] = mod
        res = {}
        for split in ("val", "test"):
            res[(split, "own")] = features(k, models, device, scen, split)
            res[(split, "paired")] = features(k, models, device, scen if scen == "no_bias" else k.PAIRED, split)  # no_bias: twin = own
        for m in ms:
            mid = m["id"]
            own_v, own_t, pr_t = res[("val", "own")][mid], res[("test", "own")][mid], res[("test", "paired")][mid]
            assert own_t["filename"] == pr_t["filename"] and (own_t["label"] == pr_t["label"]).all()
            base = {"model": mid, "scenario": scen, "subset": m["subset"], "draw": m["draw"], "seed": m["seed"], "arm": m.get("arm", "base")}
            fits = {"dfr": fit_dfr(own_v["feat"], own_v["label"], group_ids(own_v)),
                    "refit_unbalanced": fit_dfr(own_v["feat"], own_v["label"], group_ids(own_v), balanced=False)}
            if fits["dfr"] is None:
                rows.append({**base, "head": "dfr", "image_set": "skipped", "note": "a val group too small"})
                continue
            np.savez_compressed(out / f"feats_{mid.replace('/', '_')}.npz", val_own=own_v["feat"], test_own=own_t["feat"], test_paired=pr_t["feat"],
                                val_label=own_v["label"], val_bias=own_v["bias"], test_label=own_t["label"], test_bias=own_t["bias"],
                                test_names=np.array(own_t["filename"]))
            for head in ("orig", "dfr", "refit_unbalanced"):
                if head == "orig":
                    lo = {"own": own_t["logits"], "paired": pr_t["logits"]}; chosen, ng = [], []
                else:
                    coef, ic, mu, sd, chosen, ng = fits[head]
                    def hl(d, coef=coef, ic=ic, mu=mu, sd=sd):
                        z = ((d["feat"] - mu) / sd) @ coef + ic
                        return np.stack([-z / 2, z / 2], 1)
                    lo = {"own": hl(own_t), "paired": hl(pr_t)}
                flip = float((lo["own"].argmax(1) != lo["paired"].argmax(1)).mean())
                for iset, d in (("own", own_t), ("paired", pr_t)):
                    blk = head_block(k, d, lo[iset])
                    rows.append({**base, "head": head, "image_set": iset, **blk, "flip_own_vs_paired": flip,
                                 "C_chosen": json.dumps(chosen) if head != "orig" else "", "val_group_n": json.dumps(ng)})
                    if head != "orig":
                        for i, fn in enumerate(d["filename"]):
                            preds.append([mid, scen, m["subset"], m["draw"], m["seed"], iset, fn, int(d["label"][i]), int(d["bias"][i]),
                                          f"{lo[iset][i, 1] - lo[iset][i, 0]:.6g}", int(lo[iset][i].argmax()), head])
            log(f"{mid}: done (orig, dfr, refit_unbalanced)")
        del res, models
    keys = sorted({kk for r in rows for kk in r})
    with open(out / "dfr_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(out / "dfr_test_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "scenario", "subset", "draw", "seed", "image_set", "filename", "class_label", "bias_label", "logit_diff", "pred", "head"])
        w.writerows(preds)
    log(f"worker {wid} done: {len(rows)} rows")


def find_models_json():
    if CKPT_DIR:
        return Path(CKPT_DIR) / "models.json"
    hits = glob.glob("/kaggle/input/**/models.json", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"expected one models.json, got {hits}")
    return Path(hits[0])


def main():
    if os.environ.get("DFR_WORKER") is not None:
        return worker(int(os.environ["DFR_WORKER"]), int(os.environ["DFR_N"]))
    WORK.mkdir(parents=True, exist_ok=True)
    if os.environ.get("DFR_WORKER") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel", "scikit-learn"], check=True)
    if SMOKE:
        hits = glob.glob("/kaggle/input/**/kaggle/cnn_multiseed_kernel.py", recursive=True)
        root = Path(hits[0]).parents[1] if hits else Path(__file__).resolve().parents[1]
    else:
        root = Path(glob.glob("/kaggle/input/**/simba_files.json", recursive=True)[0]).parents[2]
    sys.path.insert(0, str(root))
    import torch
    k = load_k(root)
    k.SMOKE = SMOKE
    k.SUBSET, k.SUBSET_FILENAMES = "full", None
    manifest = None if SMOKE else json.loads((root / "src" / "data" / "simba_files.json").read_text())
    tables = tables_for(k, root)
    if SMOKE:  # random-weight checkpoints for the smoke test
        from src.models.resnet import build_resnet18
        cd = WORK / "smoke_ckpts"; cd.mkdir(exist_ok=True)
        meta = []
        for scen in ("near_bias", "far_bias"):
            for sd in (0, 1):
                torch.manual_seed(sd)
                p = cd / f"{scen}_{sd}.pt"
                torch.save({"model": build_resnet18(1, 2).state_dict()}, p)
                meta.append({"id": f"{scen}/smoke/seed{sd}", "scenario": scen, "subset": "full", "draw": 0, "seed": sd, "file": p.name})
        mj = cd / "models.json"; mj.write_text(json.dumps({"models": meta})); ckpt_root = cd
    else:
        mj = find_models_json(); ckpt_root = mj.parent
        meta = json.loads(mj.read_text())["models"]
        if MODEL_FILTER:
            keep = MODEL_FILTER.split(",")
            meta = [m for m in meta if any(s in m["id"] for s in keep)]
            mj = WORK / "models_used.json"; mj.write_text(json.dumps({"models": meta}))
    log(f"{len(meta)} checkpoints: {[m['id'] for m in meta]}")
    data_root = Path("/tmp/dfr_data")
    for scen in sorted({m["scenario"] for m in meta}):  # lay out each scenario once (own + paired no-bias twins)
        k.SCENARIO = scen
        k.DATA = data_root / scen
        k.RAW = Path("/tmp/dfr_raw") / scen
        n, md5 = k.layout(root, tables, manifest)
        log(f"{scen}: laid out, n_train {n}")
    cfg = {"root": str(root), "models_json": str(mj), "ckpt_root": str(ckpt_root), "data_root": str(data_root)}
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nw = max(2, ngpu) if not SMOKE else 2
    procs = []
    for w in range(nw):
        env = dict(os.environ, DFR_WORKER=str(w), DFR_N=str(nw), DFR_CFG=json.dumps(cfg), **({"CUDA_VISIBLE_DEVICES": str(w % ngpu)} if ngpu else {}))
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"worker failed: {codes}")
    rows = []
    for w in range(nw):
        rows += list(csv.DictReader(open(WORK / f"w{w}" / "dfr_results.csv")))
    keys = sorted({kk for r in rows for kk in r})
    with open(WORK / "dfr_results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    log(f"DONE: {len(rows)} rows in dfr_results.csv")
    print("RESULT_JSON", json.dumps({"dfr_rows": len(rows), "models": len(meta)}))


if __name__ == "__main__":
    sys.exit(main() or 0)
