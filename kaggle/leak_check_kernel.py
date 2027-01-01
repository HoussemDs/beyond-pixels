"""Kaggle CPU kernel: leakage check on every latent file of the study, full training splits included.
For each scenario: filenames and latent tensors of every train file (full and subsets) against val and test; duplicates inside a file;
subset files must be subsets of their full split with identical tensors. Twin files (no_bias) share subject names by design, so
overlap is checked on subject identity (leading index and anatomy/disease values in the filename) as well as on exact names."""
import glob
import hashlib
import os
import re
from pathlib import Path

import torch

files = {}
for f in sorted({os.path.realpath(h) for h in glob.glob("/kaggle/input/**/*.pt", recursive=True)}):
    d = torch.load(f, map_location="cpu", weights_only=False)
    if not isinstance(d, dict) or "latents" not in d:
        continue
    names = [str(n) for n in d["filenames"]]
    hashes = [hashlib.md5(x.contiguous().numpy().tobytes()).hexdigest() for x in d["latents"]]
    files.setdefault(Path(f).name, (names, hashes))


def subject(n):
    m = re.match(r"(\d+)_([-\d.]+)_S_([-\d.]+)_D_([-\d.]+)", n)
    return m.group(2, 3, 4) if m else n


def split_of(n):
    return "train" if "train" in n else "val" if "val" in n else "test"


lines, problems = [f"latent files read: {len(files)}"], []
for k, (n, h) in files.items():
    lines.append(f"{k}: {len(n)} rows, duplicate names {len(n) - len(set(n))}, duplicate tensors {len(h) - len(set(h))}")
    if len(n) != len(set(n)) or len(h) != len(set(h)):
        problems.append(f"duplicates inside {k}")
ev = [k for k in files if split_of(k) != "train"]
for k in [k for k in files if split_of(k) == "train"]:
    n, h = files[k]
    for e in ev:
        en, eh = files[e]
        a, b, c = len(set(n) & set(en)), len(set(h) & set(eh)), len({subject(x) for x in n} & {subject(x) for x in en})
        if a or b or c:
            problems.append(f"{k} vs {e}: names {a}, identical tensors {b}, same subject values {c}")
for a in [k for k in files if split_of(k) == "val"]:
    for b in [k for k in files if split_of(k) == "test"]:
        x = len({subject(v) for v in files[a][0]} & {subject(v) for v in files[b][0]})
        if x or set(files[a][1]) & set(files[b][1]):
            problems.append(f"{a} vs {b}: same subject values {x}, identical tensors {len(set(files[a][1]) & set(files[b][1]))}")
for k in files:
    m = re.match(r"(near_bias|no_bias|far_bias)_r0\.\d\d(_d\d)?_train\.pt", k)
    full = f"{m.group(1)}_train.pt" if m else None
    if full in files:
        ref = dict(zip(*files[full]))
        bad = sum(ref.get(n) != h for n, h in zip(*files[k]))
        lines.append(f"{k}: rows not identical to a row of {full}: {bad}")
        if bad:
            problems.append(f"{k} is not a subset of {full}: {bad}")
lines += [f"PROBLEMS: {len(problems)}"] + problems
out = Path("/kaggle/working/leakcheck")
out.mkdir(parents=True, exist_ok=True)
(out / "leak_check.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
