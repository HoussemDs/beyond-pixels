"""Paired bootstrap over the local per-subject prediction CSVs. Usage: .venv/bin/python scripts/run_bootstrap.py [--B 5000]
Writes outputs/analysis/bootstrap_summary.{md,json}. Reads outputs/manifest.csv when usable, else globs outputs/kaggle."""
import argparse
import os
import sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
from src.stats.paired_bootstrap import SEED, run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=5000)
ap.add_argument("--seed", type=int, default=SEED)
ap.add_argument("--out", default="outputs/analysis")
a = ap.parse_args()
r = run(B=a.B, seed=a.seed, out_dir=a.out)
print(f"{len(r['files'])} files, {len(r['cells'])} cells -> {a.out}/bootstrap_summary.md")
