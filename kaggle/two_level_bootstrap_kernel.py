"""Kaggle CPU kernel (no GPU quota): two-level (runs and subjects) bootstrap, scripts/two_level_bootstrap.py.
Input dataset (staged by `python scripts/two_level_bootstrap.py --stage DIR`) holds the repo layout: scripts/, src/stats/, data/ (test.csv, brain mask),
outputs/manifest.csv, the per-subject prediction CSVs of every usable run, the published comparison files, and the eight diffusion map bundles of the far audit.
Placeholders: PART (gap, far or all), B. Outputs: /kaggle/working/two_level/*.csv, *.md."""
import glob
import os
import subprocess
import sys

PART = "all"  # PLACEHOLDER
B = 5000  # PLACEHOLDER

hits = sorted(glob.glob("/kaggle/input/**/scripts/two_level_bootstrap.py", recursive=True))
assert len(hits) == 1, hits
root = os.path.dirname(os.path.dirname(os.path.realpath(hits[0])))
env = dict(os.environ, TL_ROOT=root, TL_OUT="/kaggle/working/two_level", PYTHONUNBUFFERED="1")
print("repo root", root, "part", PART, "B", B, flush=True)
r = subprocess.run([sys.executable, os.path.join(root, "scripts", "two_level_bootstrap.py"), "--part", PART, "--B", str(B)], env=env)
print("exit", r.returncode)
if r.returncode:
    raise SystemExit(r.returncode)
