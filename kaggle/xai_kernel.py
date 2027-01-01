"""Kaggle kernel: write raw XAI maps (plan sections 6, 6b, 6c) for chosen diffusion checkpoints and CNN weights.

Jobs (JOBS placeholder) run as a queue over every visible GPU, one process per GPU (use --gpu t4x2). Each job writes
/kaggle/working/outputs/xai_<tag>/ (diffusion_maps.npz or cnn_maps.npz, provenance.json, completeness check).
  {"kind": "diffusion", "tag": "full_s0", "ckpt": "diff_full_s0.pt"}
  {"kind": "cnn", "tag": "full_s0", "weights": "cnn_full_s0.pt", "dropout": 0.0}
Inputs: code dataset (src/, kaggle/cnn_multiseed_kernel.py, simba_files.json), the latents dataset (near_bias_test.pt and
no_bias_test.pt, attach ONE latents dataset), and the XAI inputs dataset holding every file named in JOBS exactly once.
CNN jobs need the SimBA test images: near_bias_test.zip and no_bias_test.zip (paired images) are downloaded once by the
helper functions of cnn_multiseed_kernel.py. SMOKE_N > 0 = smoke test (first N subjects, few noise pairs, 2 IG steps; run it
on a CPU kernel, free); MAX_WALL_MIN stops the queue cleanly (finished chunks kept, jobs resume on the next run).
A failed job never hides the others; failures.json lists them. Exit code nonzero if any job failed.
"""
import glob
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

WORK = Path("/kaggle/working")
JOBS = []  # PLACEHOLDER: list of job dicts, see the docstring
N_SUBJECTS = 0  # PLACEHOLDER: 0 = whole pre-declared subset; N = first N of it (declared before the run; used for the CNN negative controls)
SMOKE_N = 0  # PLACEHOLDER: 0 = full run, N = smoke test on the first N subjects
MAX_WALL_MIN = 0  # PLACEHOLDER: 0 = off
IG_STEPS = 16  # PLACEHOLDER: integrated-gradient steps (smoke uses 2)
N_PAIRS = 64  # PLACEHOLDER: diffusion noise pairs per subject (same as the scorer); smoke uses 4
LAT_SCEN = "near_bias"  # PLACEHOLDER: scenario of the test latents ("far_bias" for the far audit); the twin file is always no_bias_test.pt
N_BANDS = 8  # PLACEHOLDER: 8 bands merge exactly into the 4 declared bands
DATA = Path("/tmp/cnn_data")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_one(pattern):
    hits = sorted({os.path.realpath(h) for h in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)})
    if len(hits) != 1:
        raise SystemExit(f"{pattern}: expected exactly 1 match, got {len(hits)}: {hits}")
    log(f"found {pattern}: {hits[0]}")
    return Path(hits[0])


def n_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return len([l for l in out.splitlines() if l.startswith("GPU")])
    except Exception:
        return 0


def stage_cnn_data(code_root):
    """Lay out near_bias/test and paired_nobias/test with the helpers of the CNN kernel (same layout, same checks)."""
    sys.path.insert(0, str(code_root))
    spec = importlib.util.spec_from_file_location("cnnk", code_root / "kaggle" / "cnn_multiseed_kernel.py")
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    k.DATA = DATA
    k.RAW = Path("/tmp/cnn_raw")
    k.SCENARIO = LAT_SCEN
    k.RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((code_root / "src" / "data" / "simba_files.json").read_text())
    table = k.read_table(code_root / "src" / "data" / "splits" / "test.csv")
    for scen, cell in ((LAT_SCEN, LAT_SCEN), ("no_bias", "paired_nobias")):
        name = f"{scen}_test.zip"
        z = k.RAW / name
        if not (DATA / cell / "test" / ".complete").exists():
            k.download(manifest["api"] + str(manifest["zips"][name]["id"]), z, manifest["zips"][name]["bytes"])
        k.build_split(scen, "test", cell, table, z, cache=cell != "paired_nobias")
    own, pair = k.laid_filenames(LAT_SCEN, "test"), k.laid_filenames("paired_nobias", "test")
    if own != pair or sorted(own) != sorted(r["filename"] for r in table):
        raise SystemExit("own and paired test sets differ in names or order, or differ from test.csv")
    log(f"CNN test data laid out: {len(own)} subjects own and paired")


def run_queue(cmds, ngpu):
    q = queue.Queue()
    for c in cmds:
        q.put(c)
    res, lock = {}, threading.Lock()

    def worker(gpu):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "MLFLOW_DISABLE_AGENT_HINT": "1"}
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        while True:
            try:
                tag, cmd = q.get_nowait()
            except queue.Empty:
                return
            log(f"worker {gpu}: start {tag}")
            t0 = time.time()
            r = subprocess.run(cmd, cwd=str(WORK), env=env).returncode
            log(f"worker {gpu}: {tag} exit {r} after {time.time() - t0:.0f}s")
            with lock:
                res[tag] = r

    ths = [threading.Thread(target=worker, args=(g,)) for g in (range(ngpu) if ngpu else [None])]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return res


def main():
    if not JOBS:
        raise SystemExit("JOBS is empty")
    code_root = find_one("simba_files.json").parents[2]
    ng = n_gpus()
    log(f"gpus {ng}, jobs {[j['tag'] for j in JOBS]}, smoke {SMOKE_N}")
    if ng == 1 and not SMOKE_N:
        raise SystemExit("one GPU visible: BOTH-GPU RULE, refusing to run a half-empty session")
    if any(j["kind"] == "cnn" for j in JOBS):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.6.1", "nibabel"], check=True)
        stage_cnn_data(code_root)
    lat_own, lat_pair = find_one(f"{LAT_SCEN}_test.pt"), find_one("no_bias_test.pt")
    cmds = []
    for j in JOBS:
        out = WORK / "outputs" / f"xai_{j['tag']}"
        wall = ["--max-wall-min", str(MAX_WALL_MIN)] if MAX_WALL_MIN else []
        if j["kind"] == "counterfactual":
            cmd = [sys.executable, str(code_root / "src" / "xai" / "run_counterfactual.py"), "--ckpt", str(find_one(j["ckpt"])),
                   "--latents", str(lat_own), "--paired-latents", str(lat_pair), "--inputs", str(find_one("cf_inputs.npz")), "--out", str(out)]
            if SMOKE_N:
                cmd += ["--smoke"]
            cmds.append((j["tag"], cmd))
            continue
        if j["kind"] == "diffusion":
            cmd = [sys.executable, str(code_root / "src" / "xai" / "run_diffusion.py"), "--ckpt", str(find_one(j["ckpt"])),
                   "--latents", str(lat_own), "--paired-latents", str(lat_pair), "--out", str(out),
                   "--n-pairs", str(4 if SMOKE_N else N_PAIRS), "--n-bands", str(4 if SMOKE_N else N_BANDS)] + wall
        else:
            cmd = [sys.executable, str(code_root / "src" / "xai" / "run_cnn.py"), "--weights", str(find_one(j["weights"])),
                   "--data-root", str(DATA), "--cell", LAT_SCEN, "--out", str(out), "--dropout", str(j.get("dropout", 0.0)),
                   "--steps", str(2 if SMOKE_N else IG_STEPS)] + wall
        if j.get("fp32"):
            cmd += ["--fp32"]
        if j.get("save_float32"):
            cmd += ["--save-float32"]
        if j.get("latents_val"):  # precision audit on VAL latents (never test): job key latents_val = true
            cmd[cmd.index("--latents") + 1] = str(find_one(f"{LAT_SCEN}_val.pt"))
            cmd[cmd.index("--paired-latents") + 1] = str(find_one("no_bias_val.pt"))
        if j.get("n_subjects"):
            cmd += ["--n-subjects", str(j["n_subjects"])]
        if SMOKE_N:
            cmd += ["--n-subjects", str(SMOKE_N)]
        elif N_SUBJECTS:
            cmd += ["--n-subjects", str(N_SUBJECTS)]
        cmds.append((j["tag"], cmd))
    res = run_queue(cmds, ng)
    bad = {k: v for k, v in res.items() if v != 0}
    (WORK / "outputs").mkdir(parents=True, exist_ok=True)
    (WORK / "outputs" / "failures.json").write_text(json.dumps({"failed": bad, "all": res}, indent=2))
    log(f"RESULT_JSON xai_done {json.dumps({'results': res})}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
