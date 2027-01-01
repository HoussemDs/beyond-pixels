"""Write raw CNN XAI outputs for one checkpoint (plan section 6). Test split, own AND paired no_bias images.

Per subject (pre-declared subset, see src/xai/subset.py: every conflicting test subject plus the same number of aligned ones,
fixed seed) and for both the own and the paired no_bias image: integrated-gradient map (signed and absolute, sum-pooled 8^3 onto
the 22x27x20 latent grid), Grad-CAM map, margin f(x), completeness residual. Per subject also: the exact bias support on the
grid (squared difference own vs paired per block) and, for subjects whose paired image differs (bias_label 1), counterfactual
patching curves (blocks of the own image replaced by the paired image in the order of each attribution; random order as
reference). After the subjects: cascading parameter randomisation sanity maps on the first SANITY subjects.
Precision: a short calibration on the first subjects picks the first of (fp16 16 steps, fp32 16, fp32 32, fp32 64) whose median
relative completeness residual is below --max-rel-resid, so a bad fp16 or too-few-steps run is detected before the long job
and the choice is logged. Micro-batch is 1 everywhere (chunk 4 ran out of memory on a T4 on 16 Nov), with OOM backoff.
Resumable by chunk. Data layout: <data-root>/<cell>/<split>/<id>/{image.npy|image.nii.gz, meta.json}.
Usage: python src/xai/run_cnn.py --weights W.pt --data-root D --cell near_bias --paired-cell paired_nobias --out DIR
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.dataset import SimBADataset  # noqa: E402
from src.models.resnet import build_resnet18  # noqa: E402
from src.xai import cnn_maps as C  # noqa: E402
from src.xai.subset import choose_subset  # noqa: E402

ORDERS = ("morf_signed", "lerf_signed", "morf_abs")
METHODS = ("ig", "gradcam")
CONDS = [f"{m}:{k}" for m in METHODS for k in ORDERS] + ["random"]


def table_meta(ds):
    meta = [json.loads(Path(ds.split_dir, sid, "meta.json").read_text()) for sid in ds.subjects]
    return np.array([int(m["label"]) for m in meta]), np.array([int(m["bias_label"]) for m in meta])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--cell", default="near_bias")
    p.add_argument("--paired-cell", default="paired_nobias")
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--dropout", type=float, default=0.0, help="must equal the dropout the checkpoint was trained with")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--chunk-ig", type=int, default=1, help="IG interpolation points per backward pass (OOM backoff below)")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--n-subjects", type=int, default=0, help="0 = full pre-declared subset; N = first N (smoke test)")
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--max-rel-resid", type=float, default=0.25)
    p.add_argument("--max-wall-min", type=float, default=0)
    p.add_argument("--sanity-n", type=int, default=16)
    p.add_argument("--calib-n", type=int, default=4)
    a = p.parse_args(argv)
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    _cfg = {k: v for k, v in sorted(vars(a).items()) if k not in ("out", "max_wall_min", "chunk")}
    _h = hashlib.sha256(json.dumps(_cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
    _cf = out / "chunks" / "CONFIG_HASH"
    if _cf.exists() and _cf.read_text().strip() != _h:
        raise SystemExit(f"chunks in {out} were made with other settings (hash {_cf.read_text().strip()} vs {_h}); use a new --out or delete chunks")
    _cf.write_text(_h)
    print(f"config hash {_h}; torch {torch.__version__}, numpy {np.__version__}, threads {torch.get_num_threads()}", flush=True)

    state = torch.load(a.weights, map_location="cpu", weights_only=False)
    model = build_resnet18(in_ch=1, n_classes=2, dropout=a.dropout)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state["model"].items()})
    model = model.to(device).eval()
    ds_own = SimBADataset(a.data_root, a.cell, a.split, normalize=True, with_filename=True, classifier_only=True)
    ds_pair = SimBADataset(a.data_root, a.paired_cell, a.split, normalize=True, with_filename=True, classifier_only=True)
    assert len(ds_own) == len(ds_pair), "own and paired sets differ in size"
    lab_all, bias_all = table_meta(ds_own)
    idx = choose_subset(lab_all, bias_all, a.subset_seed, a.n_subjects)
    todo = [idx[s:s + a.chunk] for s in range(0, len(idx), a.chunk)]
    print(f"{len(idx)} subjects in {len(todo)} chunks, device {device.type}", flush=True)

    # --- calibration: choose precision and steps from the completeness residual on a few images (own image of subjects) ---
    cfgs = [(device.type == "cuda", a.steps), (False, a.steps), (False, 2 * a.steps), (False, 4 * a.steps)]
    if device.type != "cuda":
        cfgs = cfgs[1:]
    cfg, calib = None, []
    cal_file = out / "calibration.json"
    if cal_file.exists():
        calib = json.loads(cal_file.read_text())
        cfg = tuple(calib[-1]["cfg"]) if calib[-1]["ok"] else None
    if cfg is None:
        for amp, steps in cfgs:
            t0 = time.time()
            rel = []
            for i in idx[:a.calib_n]:
                r = C.integrated_gradients(model, ds_own[int(i)]["image"][None], steps=steps, chunk=a.chunk_ig, amp=amp)
                rel.append(abs(r["resid"]) / max(abs(r["delta"]), 1e-6))
            med = float(np.median(rel))
            ok = med <= a.max_rel_resid
            calib.append({"cfg": [amp, steps], "median_rel_resid": med, "sec": round(time.time() - t0, 1), "ok": ok})
            print(f"calibration amp={amp} steps={steps}: median rel residual {med:.3f} in {time.time() - t0:.0f}s ok={ok}", flush=True)
            cal_file.write_text(json.dumps(calib, indent=1))
            if ok:
                cfg = (amp, steps)
                break
        if cfg is None:
            raise SystemExit(f"COMPLETENESS FAILED in every configuration: {calib}")
    amp, steps = cfg
    print(f"using amp={amp} steps={steps}", flush=True)
    grid = tuple(s // C.BLOCK for s in ds_own[int(idx[0])]["image"].shape[1:])

    def maps_one(x):
        x = x[None]
        r = C.integrated_gradients(model, x, steps=steps, chunk=a.chunk_ig, amp=amp)
        r["cam"] = C.grad_cam(model, x, grid, amp=amp)
        return r

    names_all = []
    for ci, ch in enumerate(todo):
        f = out / "chunks" / f"chunk_{ci:04d}.npz"
        if f.exists():
            continue
        if a.max_wall_min and (time.time() - t_start) / 60 > a.max_wall_min:
            print(f"MAX_WALL reached before chunk {ci}: stopping, chunks kept", flush=True)
            raise SystemExit(3)
        t0 = time.time()
        rec = {k: [] for k in ("ig_own", "ig_paired", "abs_own", "abs_paired", "cam_own", "cam_paired", "fx_own", "fx_paired",
                               "delta_own", "delta_paired", "resid_own", "resid_paired", "bias_energy", "patch",
                               "names", "labels", "bias")}
        for i in ch:
            so, sp = ds_own[int(i)], ds_pair[int(i)]
            assert so["filename"] == sp["filename"] and so["label"] == sp["label"] and so["bias_label"] == sp["bias_label"]
            res = {"own": maps_one(so["image"]), "paired": maps_one(sp["image"])}
            for key in ("own", "paired"):
                r = res[key]
                rec["ig_" + key].append(r["map"]); rec["abs_" + key].append(r["abs"]); rec["cam_" + key].append(r["cam"])
                rec["fx_" + key].append(r["fx"]); rec["delta_" + key].append(r["delta"]); rec["resid_" + key].append(r["resid"])
            rec["bias_energy"].append(C.block_energy(so["image"][None], sp["image"][None]))
            curves = np.full((len(CONDS), len(C.LEVELS)), np.nan, dtype=np.float32)
            if int(so["bias_label"]) == 1:  # subjects without the bias have identical own and paired images: nothing to patch
                r, rng = res["own"], np.random.default_rng(1000 + int(i))
                attrs = {"ig": {"map": r["map"], "abs": r["abs"]}, "gradcam": {"map": r["cam"], "abs": np.abs(r["cam"])}}
                xo, xp = so["image"][None], sp["image"][None]
                for ki, cond in enumerate(CONDS):
                    if cond == "random":
                        order = C.block_order(attrs["ig"], r["fx"], "random", rng)
                    else:
                        m, k = cond.split(":")
                        order = C.block_order(attrs[m], r["fx"], k)
                    curves[ki] = C.patched_margins(model, xo, xp, order, amp=amp)
            rec["patch"].append(curves)
            rec["names"].append(so["filename"]); rec["labels"].append(so["label"]); rec["bias"].append(so["bias_label"])
        np.savez_compressed(f, **{k: np.array(v) for k, v in rec.items() if k not in ("names",)}, names=np.array(rec["names"]),
                            idx=np.array(ch))
        rel = np.abs(rec["resid_own"]) / np.maximum(np.abs(rec["delta_own"]), 1e-6)
        print(f"chunk {ci + 1}/{len(todo)} {len(ch)} subjects in {time.time() - t0:.0f}s, median rel residual "
              f"{np.median(rel):.3f}", flush=True)

    # --- cascading parameter randomisation on the first sanity subjects (own image only) ---
    san_file = out / "sanity.npz"
    nsan = min(a.sanity_n, len(idx))
    if not san_file.exists() and nsan > 0:
        t0 = time.time()
        san = {"ig": [], "cam": [], "levels": np.array(C._CASCADE)}
        for upto in range(len(C._CASCADE)):
            rm = copy.deepcopy(model)
            C.randomize_(rm, upto, seed=0)
            rm.eval()
            igs, cams = [], []
            for i in idx[:nsan]:
                x = ds_own[int(i)]["image"][None]
                igs.append(C.integrated_gradients(rm, x, steps=max(4, steps // 2), chunk=a.chunk_ig, amp=amp)["map"])
                cams.append(C.grad_cam(rm, x, grid, amp=amp))
            san["ig"].append(np.stack(igs)); san["cam"].append(np.stack(cams))
            del rm
        np.savez_compressed(san_file, ig=np.stack(san["ig"]).astype(np.float16), cam=np.stack(san["cam"]).astype(np.float16),
                            levels=san["levels"], idx=idx[:nsan])
        print(f"sanity maps for {nsan} subjects in {time.time() - t0:.0f}s", flush=True)

    parts = [np.load(out / "chunks" / f"chunk_{ci:04d}.npz") for ci in range(len(todo))]
    cat = {k: np.concatenate([q[k] for q in parts]) for k in parts[0].files}
    for k in ("ig_own", "ig_paired", "abs_own", "abs_paired", "cam_own", "cam_paired"):
        cat[k] = cat[k].astype(np.float16)
    np.savez_compressed(out / "cnn_maps.npz", **cat, steps=steps, amp=amp, grid=np.array(grid), levels=np.array(C.LEVELS),
                        conds=np.array(CONDS))
    prov = {"weights": a.weights, "cell": a.cell, "split": a.split, "n": int(len(cat["names"])), "steps": steps, "amp": amp,
            "dropout": a.dropout, "subset_seed": a.subset_seed, "n_conflicting": int((cat["labels"] != cat["bias"]).sum()),
            "median_rel_resid_own": float(np.median(np.abs(cat["resid_own"]) / np.maximum(np.abs(cat["delta_own"]), 1e-6))),
            "calibration": calib, "patch_levels": list(C.LEVELS), "patch_conds": CONDS,
            "minutes": round((time.time() - t_start) / 60, 1)}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    for ci in range(len(todo)):
        (out / "chunks" / f"chunk_{ci:04d}.npz").unlink()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
