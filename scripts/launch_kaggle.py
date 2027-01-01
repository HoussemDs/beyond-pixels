"""Build a Kaggle script-kernel folder (code + kernel-metadata.json) and push it.

  python scripts/launch_kaggle.py --account edu --slug beyond-pixels-cnn-ms --code-file kaggle/cnn_multiseed_kernel.py \
      --gpu t4 --datasets beyond-pixels-code-v2 --set SCENARIO=near_bias --set 'SEEDS=[0,1,2]' --workdir <dir> [--dry-run]

--set KEY=VALUE rewrites the top-level line `KEY = ...` of the code file. VALUE is a Python literal (3, [0,1], "x");
anything that does not parse is quoted as a string; @file.json inserts that file's JSON content as a literal.
Bare dataset / kernel names get the account's username as owner. Tokens go only through KAGGLE_API_TOKEN of the child.
"""
import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ACCOUNTS = {  # label, username, token file
    "edu": ("education", "account-a", "~/.kaggle/access_token.account-a"),
    "pro": ("professional", "account-b", "~/.kaggle/access_token"),
}
SHAPES = {"none": (False, None), "t4": (True, "NvidiaTeslaT4"), "t4x2": (True, "NvidiaTeslaT4x2")}


def literal(v):
    if v.startswith("@"):
        return repr(json.loads(Path(v[1:]).expanduser().read_text()))
    try:
        return repr(ast.literal_eval(v))
    except (ValueError, SyntaxError):
        return repr(v)


def substitute(src, sets):
    for item in sets:
        k, _, v = item.partition("=")
        if not _ or not k.isidentifier():
            sys.exit(f"bad --set {item!r}, expected KEY=VALUE")
        src, n = re.subn(rf"(?m)^{re.escape(k)}\s*=.*$", lambda m: f"{k} = {literal(v)}", src, count=1)
        if n != 1:
            sys.exit(f"placeholder {k} not found at top level of the code file")
    return src


def qualify(csv_names, user):
    return [n if "/" in n else f"{user}/{n}" for n in (csv_names or "").split(",") if n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True, choices=ACCOUNTS)
    p.add_argument("--slug", required=True)
    p.add_argument("--code-file", required=True)
    p.add_argument("--gpu", choices=SHAPES, default="none")
    p.add_argument("--datasets", default="")
    p.add_argument("--kernel-sources", default="")
    p.add_argument("--set", action="append", default=[], dest="sets")
    p.add_argument("--workdir", required=True)
    p.add_argument("--public", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", a.slug):
        sys.exit("slug must be lowercase letters, digits and dashes")
    label, user, tokfile = ACCOUNTS[a.account]
    code = Path(a.code_file)
    folder = Path(a.workdir).expanduser() / a.slug
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / code.name).write_text(substitute(code.read_text(), a.sets))
    gpu, shape = SHAPES[a.gpu]
    meta = {"id": f"{user}/{a.slug}", "title": a.slug, "code_file": code.name, "language": "python",
            "kernel_type": "script", "is_private": not a.public, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": qualify(a.datasets, user), "competition_sources": [],
            "kernel_sources": qualify(a.kernel_sources, user)}
    if shape:
        meta["machine_shape"] = shape
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"account {a.account} ({label}, {user}); folder {folder}")
    print(json.dumps(meta, indent=2))
    if a.dry_run:
        print("dry run: nothing pushed")
        return 0
    token = Path(tokfile).expanduser().read_text().strip()
    env = dict(os.environ, KAGGLE_API_TOKEN=token)
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], env=env)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
