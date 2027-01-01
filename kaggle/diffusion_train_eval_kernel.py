"""Kaggle GPU kernel (T4x2): train the latent diffusion model with torchrun on both GPUs, then score the test split
with the final checkpoint and every intermediate checkpoint seen during training (gap versus training steps).
Runs ONE cell (top-level placeholders) or a CHAIN of cells (CELLS list) in one session.

Inputs: the code dataset (src/), a latents dataset holding LATENTS_TRAIN, and a second dataset holding TEST_LATENTS.
Intermediate checkpoints are caught while training (EMA weights only, copied as the trainer writes them every
CKPT_EVERY_MIN minutes; the trainer itself keeps only the last 3). Evals run as a flat queue over both GPUs.
Every checkpoint: held-out denoising loss on VAL (descriptive budget curve, S3), accuracy and loss on the MATCHED
validation subset (S1: val volumes subsampled to the bias-label agreement of the training set, src/data/matched_val.py,
same volumes as the CNN family, DENOISE_PAIRS pairs) and the test accuracy of the own images with noise seed 0 (curve
only). Selection (S1 primary) = best matched-val accuracy, ties by lower matched-val loss, written to selection.json;
the selected checkpoint and the final checkpoint (sensitivity) both get the full protocol (E1, S6): own AND paired
no_bias images, noise seeds NOISE_SEEDS, splits test and val, per-pair error npz (final: eval_<key>/step<STEPS>/,
selected: eval_<key>/selected_step<N>/). Never selected on test. key = <SCENARIO>_<SUBSET_TAG>_d<DRAW>_seed<S>.
Every input is found by exact name and must match exactly once (E4).

Quota safety (14 Nov): training is retried (it resumes from its checkpoints) up to TRAIN_RETRIES times and the eval
only runs once the final step is reached; every subprocess has a timeout and runs in its own process group; jobs that
fail are listed in failures.json and never hide the others; MAX_WALL_MIN (0 = off) stops cleanly (exit 0) before a
cell or job that would not fit; a RESULT_JSON line is printed per cell; each finished cell is pushed to the private HF
repo HF_REPO (token = Kaggle Secret HF_TOKEN, never logged) and a cell found there (or in an attached dataset) is
skipped on the next start. The fp32 val spot check is OFF by default (it agreed 498/498): FP32_SPOT = True runs it.

Placeholders (edit by hand or via scripts/launch_kaggle.py --set): SCENARIO, TRAIN_SEED, STEPS, LATENTS_TRAIN,
TEST_LATENTS, PAIRED_TEST_LATENTS, VAL_LATENTS, PAIRED_VAL_LATENTS, SUBSET_TAG, DRAW, NOISE_SEEDS, CKPT_EVERY_MIN,
N_PAIRS, TRAIN_HINT, TEST_HINT (path substrings that disambiguate when a file name exists in two attached datasets),
CELLS (list of dicts overriding any of those keys per cell, values must be str or int; [] = the single top-level cell).
"""

import csv
import glob
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SCENARIO = "no_bias"  # PLACEHOLDER: cell id, also the checkpoint prefix
TRAIN_SEED = 0  # PLACEHOLDER
STEPS = 20000  # PLACEHOLDER
LATENTS_TRAIN = "no_bias_train.pt"  # PLACEHOLDER: train latents file name
TEST_LATENTS = "near_bias_test.pt"  # PLACEHOLDER: test latents file name (second dataset)
CKPT_EVERY_MIN = 10  # PLACEHOLDER: intermediate checkpoint interval in minutes
PAIRED_TEST_LATENTS = "no_bias_test.pt"  # PLACEHOLDER: no_bias latents of the test subjects (same filename order)
VAL_LATENTS = "near_bias_val.pt"  # PLACEHOLDER
PAIRED_VAL_LATENTS = "no_bias_val.pt"  # PLACEHOLDER
SUBSET_TAG = "full"  # PLACEHOLDER: full, r0.80, r0.95, n740 (recorded in every output)
DRAW = 0  # PLACEHOLDER: subsample draw index (0, 1, 2) of the training subset
AUG = "none"  # PLACEHOLDER: "light" = latent-space augmentation arm (sub-voxel shift, intensity scale, noise; no flips)
BALANCE = False  # PLACEHOLDER: True = group-balanced sampling over class x bias of the training rows (3 Dec amendment)
NOISE_SEEDS = "0,1,2"  # PLACEHOLDER: scorer noise seeds for the final checkpoint
N_PAIRS = 64  # PLACEHOLDER: scorer noise pairs per volume
DENOISE_PAIRS = 32  # PLACEHOLDER: pairs of the per-checkpoint val denoising loss / matched-val accuracy (selection)
FP32_SPOT = False  # PLACEHOLDER: fp32 spot check of the final checkpoint on val (S6); agreed 498/498, run once per scenario
TRAIN_HINT = ""  # PLACEHOLDER: path substring selecting the train latents dataset if the name is ambiguous
TEST_HINT = ""  # PLACEHOLDER: same for the test/val latents dataset
CELLS = []  # PLACEHOLDER: chain of cells, each a dict overriding the per-cell keys above ([] = single cell)
MAX_WALL_MIN = 0  # PLACEHOLDER: stop cleanly before a cell or job that would not fit (0 = no limit)
TRAIN_TIMEOUT_MIN = 60  # PLACEHOLDER: kill a hung torchrun after this long (training normally takes about 15 min)
JOB_TIMEOUT_MIN = 40  # PLACEHOLDER: kill a hung eval job after this long
TRAIN_RETRIES = 2  # PLACEHOLDER: extra torchrun attempts after a crash (training resumes from its checkpoints)
HF_REPO = os.environ.get("HF_REPO", "")  # PLACEHOLDER: private HF dataset repo ("" = off)

PER_CELL = ("SCENARIO", "TRAIN_SEED", "STEPS", "LATENTS_TRAIN", "TEST_LATENTS", "PAIRED_TEST_LATENTS", "VAL_LATENTS",
            "PAIRED_VAL_LATENTS", "SUBSET_TAG", "DRAW", "TRAIN_HINT", "TEST_HINT", "AUG", "BALANCE")
DEFAULTS = {k: globals()[k] for k in PER_CELL}
WORK = Path("/kaggle/working")
OUT = WORK / "outputs"
KEY = TRAIN_OUT = CURVE = EVAL_OUT = CK = None


def set_cell(cfg=None):
    """Make the per-cell globals those of one cell and derive every output path from its key."""
    global KEY, TRAIN_OUT, CURVE, EVAL_OUT, CK
    unknown = set(cfg or {}) - set(PER_CELL)
    if unknown:
        raise SystemExit(f"unknown cell keys {sorted(unknown)}; allowed {PER_CELL}")
    g = globals()
    for k in PER_CELL:
        g[k] = (cfg or {}).get(k, DEFAULTS[k])
    KEY = f"{SCENARIO}_{SUBSET_TAG}_d{DRAW}_seed{TRAIN_SEED}" + ("" if AUG == "none" else f"_aug{AUG}") + ("_bal" if BALANCE else "")
    TRAIN_OUT = OUT / f"diffusion_{KEY}"
    CURVE = TRAIN_OUT / "curve_ckpts"
    EVAL_OUT = OUT / f"eval_{KEY}"
    CK = re.compile(rf"^{re.escape(SCENARIO)}_ckpt_(\d+)\.pt$")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_one(pattern, under=None):
    """Exactly one match under /kaggle/input (deduplicated by real path), else raise. Never relies on glob order."""
    hits = sorted({os.path.realpath(h) for h in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
                   if under is None or under in h})
    if len(hits) != 1:
        raise SystemExit(f"{pattern} (under={under!r}): expected exactly 1 match, got {len(hits)}: {hits}")
    log(f"found {pattern}: {hits[0]}")
    return Path(hits[0])


def sibling_or_find(anchor, name):
    p = anchor.parent / name
    return p if p.exists() else find_one(name, TEST_HINT or None)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def run_group(argv, timeout_min, env=None):
    """Run a command in its own process group with a timeout (kills torchrun children too). Returns rc or 'timeout'."""
    env = {**os.environ, **(env or {}), "NCCL_ASYNC_ERROR_HANDLING": "1", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
           "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen([str(a) for a in argv], cwd=str(WORK), env=env, start_new_session=True)
    try:
        return p.wait(timeout=timeout_min * 60)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        return "timeout"


def write_provenance(latents, test, extra):
    import torch

    d = torch.load(latents, map_location="cpu", weights_only=False)
    names = list(d["filenames"])
    prov = {"scenario": SCENARIO, "subset": SUBSET_TAG, "draw": DRAW, "train_seed": TRAIN_SEED, "steps": STEPS,
            "train_latents": str(latents), "n_train": len(names), "train_latents_md5": md5_file(latents),
            "train_filenames_md5": hashlib.md5("\n".join(names).encode()).hexdigest(),
            "test_latents": str(test), "python": sys.version.split()[0], "torch": torch.__version__,
            "cuda": torch.version.cuda, "balance": BALANCE, **extra}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"provenance_{KEY}.json").write_text(json.dumps(prov, indent=2))
    log("provenance " + json.dumps(prov))
    return prov


def snapshot(ckdir):
    """Copy the EMA weights of every checkpoint not yet captured into CURVE."""
    import torch

    CURVE.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(ckdir).glob(f"{SCENARIO}_ckpt_*.pt")):
        m = CK.match(p.name)
        dest = CURVE / p.name
        if not m or dest.exists():
            continue
        try:
            st = torch.load(p, map_location="cpu", weights_only=False)
            tmp = dest.with_name(dest.name + ".tmp")
            torch.save({"step": st["step"], "seed": st.get("seed"), "cell_id": st.get("cell_id"), "ema": st["ema"]}, tmp)
            os.replace(tmp, dest)
            log(f"captured checkpoint step {m.group(1)}")
        except Exception as exc:  # a file replaced mid-read is retried on the next poll
            log(f"snapshot of {p.name} failed: {exc}")


def watch(ckdir, stop):
    while not stop.is_set():
        snapshot(ckdir)
        stop.wait(20)


def eval_cmds(code_root, step, ckpt, final, paths, d=None, denoise=True):
    """(marker file, kind, argv) list for one checkpoint."""
    d = d or EVAL_OUT / f"step{step}"
    base = [sys.executable, str(code_root / "src" / "eval_real.py"), "--ckpt", str(ckpt), "--scenario", SCENARIO,
            "--n-pairs", str(N_PAIRS), "--train-seed", str(TRAIN_SEED), "--subset-tag", SUBSET_TAG, "--draw", str(DRAW),
            "--train-latents", str(paths["train"])]
    test, ptest, val, pval = paths["test"], paths["ptest"], paths["val"], paths["pval"]
    cmds = []
    if final:
        cmds += [(d / f"{SCENARIO}_test_summary.json", "final_test",
                  base + ["--latents", str(test), "--paired-latents", str(ptest), "--split-name", "test",
                          "--noise-seeds", str(NOISE_SEEDS), "--out", str(d)]),
                 (d / f"{SCENARIO}_val_summary.json", "final_val",
                  base + ["--latents", str(val), "--paired-latents", str(pval), "--split-name", "val",
                          "--noise-seeds", str(NOISE_SEEDS), "--out", str(d)])]
        if FP32_SPOT:
            cmds.append((d / "fp32_val" / f"{SCENARIO}_val_summary.json", "fp32",
                         base + ["--latents", str(val), "--split-name", "val", "--noise-seeds", "0", "--fp32",
                                 "--out", str(d / "fp32_val")]))
    else:
        cmds.append((d / f"{SCENARIO}_test_summary.json", "curve_test",
                     base + ["--latents", str(test), "--split-name", "test", "--noise-seeds", "0", "--out", str(d)]))
    if denoise:
        cmds.append((d / f"{SCENARIO}_val_denoise_loss.json", "denoise",
                     base + ["--latents", str(val), "--split-name", "val", "--denoise-only", "--denoise-pairs",
                             str(DENOISE_PAIRS), "--out", str(d)]))
    return cmds


def run_flat(jobs, failures, ngpu=2):
    """jobs: list of (marker, kind, argv), in priority order. One worker per GPU pulls from the queue, so the long
    final-checkpoint jobs spread over both GPUs. A failure is recorded and the queue continues."""
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                marker, kind, argv = q.get_nowait()
            except queue.Empty:
                return
            if marker.exists():
                continue
            if MAX_WALL_MIN and (time.time() - T0) / 60 > MAX_WALL_MIN - (12 if kind.startswith("final") else 2):
                with lock:
                    failures.append({"job": marker.name, "kind": kind, "reason": "skipped_wall_clock"})
                continue
            log(f"eval gpu{gpu} {kind}: {marker.parent.name}/{marker.name}")
            t0 = time.time()
            rc = run_group(argv, JOB_TIMEOUT_MIN, {"CUDA_VISIBLE_DEVICES": str(gpu)})
            log(f"eval gpu{gpu} {kind} exit {rc} after {time.time() - t0:.0f}s")
            if rc != 0:
                with lock:
                    failures.append({"job": marker.name, "kind": kind, "reason": f"rc={rc}", "step_dir": marker.parent.name})

    ths = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    [t.start() for t in ths]
    [t.join() for t in ths]


def evaluate_all(code_root, paths, failures):
    jobs = sorted(((int(CK.match(p.name).group(1)), p) for p in CURVE.glob("*.pt") if CK.match(p.name)))
    final_step = jobs[-1][0] if jobs else None
    flat = []
    for s, p in reversed(jobs):  # newest (final) checkpoint first: its test and val jobs go to different GPUs
        flat += eval_cmds(code_root, s, p, s == final_step, paths)
    flat.sort(key=lambda j: 0 if j[1].startswith("final") else (1 if j[1] == "denoise" else 2))  # long jobs first
    log(f"{len(jobs)} checkpoints, final step {final_step}, {len(flat)} jobs")
    run_flat(flat, failures)
    sel = select_checkpoint()  # S1 primary rule, val only; the final step is the labelled sensitivity
    if sel is not None and sel != final_step:
        d = EVAL_OUT / f"selected_step{sel}"
        cmds = eval_cmds(code_root, sel, CURVE / f"{SCENARIO}_ckpt_{sel}.pt", True, paths, d=d, denoise=False)
        run_flat([c for c in cmds if c[1] != "fp32"], failures)


def select_checkpoint():
    """S1 primary rule: best matched-val accuracy over the captured checkpoints, ties by lower matched-val loss, then
    the later step. Uses val only. Returns the step or None."""
    rows = []
    for d in EVAL_OUT.glob("step*"):
        f = d / f"{SCENARIO}_val_denoise_loss.json"
        if f.exists() and "matched_val_acc" in (j := json.loads(f.read_text())):
            rows.append({"step": int(d.name[4:]), "matched_val_acc": j["matched_val_acc"],
                         "matched_val_loss_true_label": j["matched_val_loss_true_label"],
                         "matched_val_n": j["matched_val_n"], "names_md5": j["matched_val_names_md5"]})
    rows.sort(key=lambda r: (-r["matched_val_acc"], r["matched_val_loss_true_label"], -r["step"]))
    sel = rows[0]["step"] if rows else None
    (OUT / f"selection_{KEY}.json").write_text(json.dumps(
        {"rule": "best matched-val accuracy, ties lower matched-val loss then later step; val only",
         "selected_step": sel, "denoise_pairs": DENOISE_PAIRS, "candidates": rows}, indent=2))
    log(f"selected step {sel} of {[r['step'] for r in rows]}")
    return sel


def write_curve():
    rows = []
    for d in sorted(EVAL_OUT.glob("step*"), key=lambda d: int(d.name[4:])):
        f = d / f"{SCENARIO}_test_summary.json"
        if f.exists():
            j = json.loads(f.read_text())
            dl = d / f"{SCENARIO}_val_denoise_loss.json"
            dj = json.loads(dl.read_text()) if dl.exists() else {}
            rows.append({"step": int(d.name[4:]), "train_seed": TRAIN_SEED, "acc_all": j["acc_all"],
                         "acc_aligned": j["acc_aligned"], "acc_conflicting": j["acc_conflicting"],
                         "gap": j["gap_aligned_minus_conflicting"],
                         "val_matched_acc": dj.get("matched_val_acc", ""),
                         "val_matched_loss_true_label": dj.get("matched_val_loss_true_label", ""),
                         "val_denoise_loss_true_label": dj.get("loss_true_label", ""),
                         "val_denoise_loss_mean_labels": dj.get("loss_mean_labels", "")})
    if rows:
        with open(OUT / f"curve_{KEY}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    log("curve: " + json.dumps(rows))
    return rows


def train_complete():
    ck = [int(CK.match(p.name).group(1)) for p in (TRAIN_OUT / "checkpoints").glob(f"{SCENARIO}_ckpt_*.pt") if CK.match(p.name)]
    return (TRAIN_OUT / "summary.json").exists() and bool(ck) and max(ck) == STEPS


def cell_id():
    from src.utils.persist import config_id
    return config_id({"steps": STEPS, "batch": 8, "n_pairs": N_PAIRS, "noise": str(NOISE_SEEDS), "dp": DENOISE_PAIRS,
                      "train": LATENTS_TRAIN, "subset": SUBSET_TAG, "draw": DRAW,
                      **({"balance": True} if BALANCE else {}), **({"aug": AUG} if AUG != "none" else {})})


def push_cell(persist, curve_rows, failures):
    """Push the small, valuable part of a finished cell to HF: evals, selection, curve, provenance, final EMA weights."""
    stage = OUT / f"push_{KEY}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copytree(EVAL_OUT, stage / EVAL_OUT.name)
    for f in (OUT / f"provenance_{KEY}.json", OUT / f"selection_{KEY}.json", OUT / f"curve_{KEY}.csv",
              TRAIN_OUT / "summary.json"):
        if f.exists():
            shutil.copy(f, stage / (f.name if f.name != "summary.json" else f"train_summary_{KEY}.json"))
    fin = CURVE / f"{SCENARIO}_ckpt_{STEPS}.pt"
    if fin.exists():
        shutil.copy(fin, stage / fin.name)
    (stage / "done.json").write_text(json.dumps({"key": KEY, "cfg": cell_id(), "failures": failures}))
    ok = persist.push_dir(stage, HF_REPO, f"diff_{KEY}_{cell_id()}", note=f"diffusion {KEY}")
    shutil.rmtree(stage, ignore_errors=True)
    return ok


def run_cell(persist, code_root_hint=None):
    """Train (with retries) then evaluate one cell. Returns (status, rc)."""
    if SCENARIO.startswith("no_bias") and not (TEST_LATENTS.startswith("no_bias") and VAL_LATENTS.startswith("no_bias")):
        raise SystemExit("no_bias scenario: set TEST_LATENTS=no_bias_test.pt, VAL_LATENTS=no_bias_val.pt (own images "
                         "must be the no_bias ones; paired = no_bias too, null by construction)")
    code_root = find_one("train_real.py").parents[1]
    sys.path.insert(0, str(code_root))
    latents = find_one(LATENTS_TRAIN, TRAIN_HINT or None)
    test = find_one(TEST_LATENTS, TEST_HINT or None)
    paths = {"train": latents, "test": test, "ptest": sibling_or_find(test, PAIRED_TEST_LATENTS),
             "val": sibling_or_find(test, VAL_LATENTS), "pval": sibling_or_find(test, PAIRED_VAL_LATENTS)}
    log(f"cell {KEY}: code {code_root} paths {paths}")
    write_provenance(latents, test, {"code_root": str(code_root), "paths": {k: str(v) for k, v in paths.items()}})
    ckdir = TRAIN_OUT / "checkpoints"
    stop = threading.Event()
    th = threading.Thread(target=watch, args=(ckdir, stop), daemon=True)
    th.start()
    cmd = ["torchrun", "--standalone", "--nproc_per_node=2", str(code_root / "src" / "train_real.py"),
           "--latents", str(latents), "--out", str(TRAIN_OUT), "--scenario", SCENARIO, "--steps", str(STEPS),
           "--batch", "8", "--seed", str(TRAIN_SEED), "--ckpt-every-min", str(CKPT_EVERY_MIN), "--aug", AUG] + (["--balance"] if BALANCE else [])
    rc = None
    for attempt in range(1, TRAIN_RETRIES + 2):
        if train_complete():
            rc = 0
            break
        log(f"launch (attempt {attempt}) " + " ".join(cmd))
        rc = run_group(cmd, TRAIN_TIMEOUT_MIN, {"REQUIRE_GPUS": "2"})
        log(f"train exit {rc}")
        if rc == 0 and train_complete():
            break
        if not persist.wall_ok(MAX_WALL_MIN, 5):
            break
    stop.set()
    th.join()
    snapshot(ckdir)  # catches the final checkpoint
    if not train_complete():
        log(f"training of {KEY} did not reach step {STEPS} (rc={rc}); NOT evaluating a partial run as final")
        return "train_incomplete", 4
    failures = []
    evaluate_all(code_root, paths, failures)
    rows = write_curve()
    for p in CURVE.glob("*.tmp"):
        p.unlink()
    (OUT / f"failures_{KEY}.json").write_text(json.dumps(failures, indent=2))
    final_ok = (EVAL_OUT / f"step{STEPS}" / f"{SCENARIO}_test_summary.json").exists()
    payload = {"key": KEY, "cfg": cell_id(), "final_test_ok": final_ok, "failures": failures,
               "minutes": round(persist.elapsed_min(), 1)}
    fs = EVAL_OUT / f"step{STEPS}" / f"{SCENARIO}_test_summary.json"
    if final_ok:
        sm = json.loads(fs.read_text())
        payload.update(own_mean=sm.get("own", {}).get("mean"), paired_mean=sm.get("paired", {}).get("mean"))
    persist.result_line("diffusion_cell_done", payload)
    push_cell(persist, rows, failures)
    (OUT / f"done_{KEY}.json").write_text(json.dumps({"key": KEY, "cfg": cell_id(), "final_test_ok": final_ok}))
    return ("ok" if final_ok else "final_eval_missing"), (0 if final_ok else 3)


def main():
    global T0
    cells = list(CELLS) or [{}]
    code_hint = find_one("train_real.py").parents[1]
    sys.path.insert(0, str(code_hint))
    from src.utils import persist

    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cell_min, worst = None, 0
    for i, cfg in enumerate(cells):
        set_cell(cfg)
        if (OUT / f"done_{KEY}.json").exists():
            log(f"cell {KEY}: already done in this session, skipped")
            continue
        if persist.restore_dir(HF_REPO, f"diff_{KEY}_{cell_id()}", OUT / f"restored_{KEY}", marker="done.json",
                               attached_glob=f"/kaggle/input/**/diff_{KEY}_*/done.json"):
            log(f"cell {KEY}: restored from HF or an attached dataset, skipped")
            continue
        if cell_min is not None and not persist.wall_ok(MAX_WALL_MIN, 1.15 * cell_min):
            log(f"cell {KEY}: does not fit MAX_WALL_MIN={MAX_WALL_MIN} (elapsed {persist.elapsed_min():.0f} min, a cell takes "
                f"about {cell_min:.0f}); stopping cleanly, finished cells are kept")
            break
        t0 = time.time()
        status, rc = run_cell(persist)
        cell_min = (time.time() - t0) / 60
        log(f"cell {KEY}: {status} in {cell_min:.1f} min")
        worst = worst or rc
    return worst


T0 = time.time()

if __name__ == "__main__":
    raise SystemExit(main())
