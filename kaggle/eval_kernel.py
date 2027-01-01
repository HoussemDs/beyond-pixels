"""Kaggle GPU kernel: score a trained diffusion checkpoint (eval only, no retraining) with the full protocol.

Scores splits test and val, own AND paired no_bias images, noise seeds NOISE_SEEDS, saves per-pair error npz and the
prediction CSV (src/eval_real.py), the held-out val denoising loss of every checkpoint of the chosen training run,
and an fp32 val spot check. Inputs: the code dataset (src/eval_real.py), a latents dataset holding <LATENTS_PREFIX>_test.pt
/ _val.pt and <PAIRED_PREFIX>_test.pt / _val.pt, and ONE training kernel output (kernel_sources) holding
<SCENARIO>_ckpt_<step>.pt. Every input must match exactly once; if checkpoints sit in several directories (several
training kernels attached) set CKPT_HINT to a substring that selects one, otherwise the kernel stops.
Outputs: /kaggle/working/outputs/eval_<SCENARIO>/ (+ step<N>/ for denoise loss, fp32_val/), provenance json.
Env vars (or edit): EVAL_SCENARIO, LATENTS_PREFIX, PAIRED_PREFIX, SUBSET_TAG, TRAIN_SEED, NOISE_SEEDS, CKPT_HINT,
LATENTS_HINT, TRAIN_LATENTS (train latents file name: logs n_train and enables the matched-val metrics of the denoise-only
jobs), EXPECT_STEP, DRAW (subsample draw 0/1/2), FP32_SPOT (0 default: the fp32 val check agreed 498/498 and is run once per
scenario, set 1 to run it), MAX_WALL_MIN (0 = off), JOB_TIMEOUT_MIN (40), HF_REPO (private HF dataset repo, "" = off).
Jobs run as a queue over every visible GPU (use --gpu t4x2 for two workers); a failed job never hides the others:
failures.json lists them and the exit code is nonzero only if a final-checkpoint test or val job failed. Note: a training kernel output holds checkpoints/ (last 3) and, for the train+eval kernel, curve_ckpts/
(EMA copies): set CKPT_HINT=checkpoints, otherwise two directories match and the kernel stops.
"""

import glob
import hashlib
import json
import os
import re
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

WORK = Path("/kaggle/working")
SCENARIO = os.environ.get("EVAL_SCENARIO", "near_bias")
LATENTS_PREFIX = os.environ.get("LATENTS_PREFIX", SCENARIO)
PAIRED_PREFIX = os.environ.get("PAIRED_PREFIX", "no_bias")
SUBSET_TAG = os.environ.get("SUBSET_TAG", "full")
TRAIN_SEED = os.environ.get("TRAIN_SEED", "0")
NOISE_SEEDS = os.environ.get("NOISE_SEEDS", "0,1,2")
CKPT_HINT = os.environ.get("CKPT_HINT", "")
LATENTS_HINT = os.environ.get("LATENTS_HINT", "")
TRAIN_LATENTS = os.environ.get("TRAIN_LATENTS", "")
N_PAIRS = os.environ.get("N_PAIRS", "64")
EXPECT_STEP = int(os.environ.get("EXPECT_STEP", "20000"))  # final step the training run must have reached (0 = no check)
DRAW = os.environ.get("DRAW", "0")
FP32_SPOT = os.environ.get("FP32_SPOT", "0") == "1"
MAX_WALL_MIN = float(os.environ.get("MAX_WALL_MIN", "0"))
JOB_TIMEOUT_MIN = float(os.environ.get("JOB_TIMEOUT_MIN", "40"))
HF_REPO = os.environ.get("HF_REPO", "")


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


def find_ckpts():
    """All checkpoints of exactly one training run directory, sorted by step."""
    pat = re.compile(rf"^{re.escape(SCENARIO)}_ckpt_(\d+)\.pt$")
    hits = [h for h in glob.glob(f"/kaggle/input/**/{SCENARIO}_ckpt_*.pt", recursive=True)
            if pat.match(Path(h).name) and (not CKPT_HINT or CKPT_HINT in h)]
    dirs = sorted({os.path.dirname(os.path.realpath(h)) for h in hits})
    if len(dirs) != 1:
        raise SystemExit(f"{SCENARIO} checkpoints: need exactly 1 directory, got {len(dirs)}: {dirs} (set CKPT_HINT)")
    ck = sorted({os.path.realpath(h) for h in hits}, key=lambda p: int(pat.match(Path(p).name).group(1)))
    log(f"checkpoints in {dirs[0]}: {[Path(c).name for c in ck]}")
    return [Path(c) for c in ck]


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def n_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return max(1, len([l for l in out.splitlines() if l.startswith("GPU")]))
    except Exception:
        return 1


def run_queue(jobs, ngpu, persist):
    """jobs: list of (kind, cmd). Workers (one per GPU) pull jobs in order (longest first). Returns {kind: rc} and failures."""
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    results, lock = {}, threading.Lock()

    def worker(gpu):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
        while True:
            try:
                kind, cmd = q.get_nowait()
            except queue.Empty:
                return
            if not persist.wall_ok(MAX_WALL_MIN, 12 if kind in ("test", "val") else 2):
                with lock:
                    results[kind + ":" + cmd[-1]] = "skipped_wall_clock"
                log(f"gpu{gpu}: skipping {kind} job, MAX_WALL_MIN={MAX_WALL_MIN} reached")
                continue
            log(f"gpu{gpu}: run {kind} " + " ".join(cmd[2:]))
            t0 = time.time()
            try:
                r = subprocess.run(cmd, cwd=str(WORK), env=env, timeout=JOB_TIMEOUT_MIN * 60).returncode
            except subprocess.TimeoutExpired:
                r = "timeout"
            log(f"gpu{gpu}: {kind} exit {r} after {time.time() - t0:.0f}s")
            with lock:
                results[kind + ":" + cmd[-1]] = r

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return results


def main():
    code_root = find_one("eval_real.py").parents[1]
    sys.path.insert(0, str(code_root))
    from src.utils import persist

    ckpts = find_ckpts()
    ckpt = ckpts[-1]
    last_step = int(re.search(r"_ckpt_(\d+)", ckpt.name).group(1))
    if EXPECT_STEP and last_step != EXPECT_STEP:
        raise SystemExit(f"newest checkpoint is step {last_step}, expected {EXPECT_STEP}: training incomplete or wrong run")
    lat = {k: find_one(f"{pre}_{sp}.pt", LATENTS_HINT or None)
           for k, (pre, sp) in {"test": (LATENTS_PREFIX, "test"), "val": (LATENTS_PREFIX, "val"),
                                "ptest": (PAIRED_PREFIX, "test"), "pval": (PAIRED_PREFIX, "val")}.items()}
    train = find_one(TRAIN_LATENTS, LATENTS_HINT or None) if TRAIN_LATENTS else None
    out = WORK / "outputs" / f"eval_{SCENARIO}"
    ngpu = n_gpus()
    ck_md5 = md5_file(ckpt)
    prov = {"scenario": SCENARIO, "subset": SUBSET_TAG, "draw": DRAW, "train_seed": TRAIN_SEED, "code_root": str(code_root),
            "checkpoints": [str(c) for c in ckpts], "final_ckpt": str(ckpt), "final_ckpt_md5": ck_md5,
            "latents": {k: str(v) for k, v in lat.items()}, "train_latents": str(train) if train else None,
            "n_gpus": ngpu, "fp32_spot": FP32_SPOT}
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    log("provenance " + json.dumps(prov))
    base = [sys.executable, str(code_root / "src" / "eval_real.py"), "--scenario", SCENARIO, "--n-pairs", str(N_PAIRS),
            "--train-seed", str(TRAIN_SEED), "--subset-tag", SUBSET_TAG, "--draw", str(DRAW)] + (
                ["--train-latents", str(train)] if train else [])
    jobs = [("test", base + ["--ckpt", str(ckpt), "--latents", str(lat["test"]), "--paired-latents", str(lat["ptest"]),
                             "--split-name", "test", "--noise-seeds", str(NOISE_SEEDS), "--out", str(out)]),
            ("val", base + ["--ckpt", str(ckpt), "--latents", str(lat["val"]), "--paired-latents", str(lat["pval"]),
                            "--split-name", "val", "--noise-seeds", str(NOISE_SEEDS), "--out", str(out)])]
    if FP32_SPOT:
        jobs.append(("fp32", base + ["--ckpt", str(ckpt), "--latents", str(lat["val"]), "--split-name", "val",
                                     "--noise-seeds", "0", "--fp32", "--out", str(out / "fp32_val")]))
    for c in ckpts:  # held-out val denoising loss of every checkpoint (descriptive, S3)
        step = re.search(r"_ckpt_(\d+)", c.name).group(1)
        jobs.append(("denoise", base + ["--ckpt", str(c), "--latents", str(lat["val"]), "--split-name", "val",
                                        "--denoise-only", "--out", str(out / f"step{step}")]))
    results = run_queue(jobs, ngpu, persist)
    bad = {k: v for k, v in results.items() if v != 0}
    (out / "failures.json").write_text(json.dumps({"failed_or_skipped": bad, "all": results}, indent=2))
    summ = {}
    for sp in ("test", "val"):
        f = out / f"{SCENARIO}_{sp}_summary.json"
        if f.exists():
            sm = json.loads(f.read_text())
            summ[sp] = {"own_mean": sm.get("own", {}).get("mean"), "paired_mean": sm.get("paired", {}).get("mean"),
                        "primary_gap": sm.get("primary", {}).get("gap_aligned_minus_conflicting")}
    persist.result_line("eval_done", {"scenario": SCENARIO, "subset": SUBSET_TAG, "draw": DRAW, "train_seed": TRAIN_SEED,
                                      "ckpt_md5": ck_md5[:8], "step": last_step, "failed": bad, "summary": summ,
                                      "minutes": round(persist.elapsed_min(), 1)})
    persist.push_dir(out, HF_REPO, f"eval_{SCENARIO}_{SUBSET_TAG}_d{DRAW}_s{TRAIN_SEED}_{ck_md5[:8]}",
                     note=f"eval {SCENARIO} {SUBSET_TAG} seed {TRAIN_SEED}")
    final_fail = [k for k, v in bad.items() if k.split(":")[0] in ("test", "val") and v != "skipped_wall_clock"]
    raise SystemExit(1 if final_fail else 0)


if __name__ == "__main__":
    main()
