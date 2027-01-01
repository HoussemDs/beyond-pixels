"""Kaggle script-kernel entry point. Copies the code dataset to the working dir, installs the tracking
library, runs the CPU smoke test, then runs the two-GPU training check under torchrun.
Everything the run writes goes under /kaggle/working/outputs so it downloads from the Output tab.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
CODE = WORK / "code"
OUT = WORK / "outputs"
LOG = OUT / "kernel.log"


def run(cmd, cwd, env=None, log=None):
    print("$", " ".join(map(str, cmd)), flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
        if log is not None:
            log.write(line)
            log.flush()
    code = proc.wait()
    if code != 0:
        raise SystemExit(f"step failed with exit {code}: {' '.join(map(str, cmd))}")


def find_input():
    hits = sorted(Path("/kaggle/input").rglob("gpu_bench.py"), key=lambda p: len(p.parts))
    if not hits:
        raise SystemExit("code dataset not found under /kaggle/input (expected src/gpu_bench.py)")
    return hits[0].parent.parent


def collect_smoke():
    src = CODE / "outputs"
    if src.exists():
        shutil.copytree(src, OUT / "code_outputs", dirs_exist_ok=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if CODE.exists():
        shutil.rmtree(CODE)
    shutil.copytree(find_input(), CODE, ignore=shutil.ignore_patterns("__pycache__", ".venv"))
    with open(LOG, "a") as log:
        log.write(f"started {time.strftime('%Y-%m-%dT%H:%M:%S')} python {sys.version.split()[0]}\n")
        try:
            run([sys.executable, "-m", "pip", "install", "-q", "mlflow"], CODE, log=log)
            run([sys.executable, "-c", "import torch;print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'devices', torch.cuda.device_count())"], CODE, log=log)
            run([sys.executable, "src/smoke_test.py"], CODE, log=log)
            env = dict(os.environ, REQUIRE_GPUS="2")
            run(["torchrun", "--standalone", "--nproc_per_node=2", "src/gpu_bench.py",
                 "--out", str(OUT / "gpu_bench"), "--n", "512", "--steps", "3000", "--batch", "8"],
                CODE, env=env, log=log)
        finally:
            collect_smoke()
            log.write(f"finished {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")


if __name__ == "__main__":
    main()
