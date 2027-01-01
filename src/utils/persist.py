"""Quota-kill insurance: push finished seeds/cells to a private Hugging Face dataset repo and restore them later.

Token: only from the env var HF_TOKEN or the Kaggle Secret named HF_TOKEN. It is never logged, written or passed on
a command line. Without a token every function is a logged no-op, so a run never fails because of persistence.
Also provides the wall-clock guard shared by the kernels (MAX_WALL_MIN) and the RESULT_JSON live-log line.
"""

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

_START = time.time()


class WallClockStop(Exception):
    """Raised when the next unit of work would not fit before MAX_WALL_MIN. Kernels catch it and exit 0."""


def elapsed_min():
    return (time.time() - _START) / 60.0


def wall_ok(max_wall_min, need_min=0.0):
    """True if need_min more minutes still fit inside max_wall_min (0 or None = no limit)."""
    return not max_wall_min or elapsed_min() + need_min <= max_wall_min


def result_line(tag, payload):
    """One compact line in the live Kaggle log: survives a hard kill, readable in the UI."""
    print("RESULT_JSON " + tag + " " + json.dumps(payload, sort_keys=True, default=str), flush=True)


def config_id(cfg):
    """Short stable id of a config dict, so two protocols never share a restore path."""
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


def get_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def _api(repo):
    tok = get_token()
    if not repo or not tok:
        print("[persist] no HF repo or token: push/restore skipped", flush=True)
        return None
    try:
        from huggingface_hub import HfApi
    except ImportError:
        import subprocess
        import sys

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)
        try:
            from huggingface_hub import HfApi
        except ImportError:
            print("[persist] huggingface_hub not importable: skipped", flush=True)
            return None
    api = HfApi(token=tok)
    try:
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    except Exception as exc:
        print(f"[persist] cannot create or open repo {repo}: {type(exc).__name__}", flush=True)
        return None
    return api


def push_dir(local_dir, repo, path_in_repo, note=""):
    """Upload a folder. Returns True on success. Failure is logged and never raised."""
    api = _api(repo)
    if api is None:
        return False
    try:
        api.upload_folder(folder_path=str(local_dir), path_in_repo=path_in_repo, repo_id=repo, repo_type="dataset",
                          commit_message=(note or f"add {path_in_repo}")[:200])
        print(f"[persist] pushed {path_in_repo} to {repo}", flush=True)
        return True
    except Exception as exc:
        print(f"[persist] push failed for {path_in_repo}: {type(exc).__name__}: {str(exc)[:150]}", flush=True)
        return False


def restore_dir(repo, path_in_repo, dest, marker="summary.json", attached_glob=None):
    """Restore a finished unit (one that contains `marker`) into dest from an attached dataset, else from HF.
    Returns True if dest now holds a finished unit."""
    dest = Path(dest)
    if (dest / marker).exists():
        return True
    if attached_glob:
        import glob

        hits = sorted(glob.glob(attached_glob, recursive=True))
        if hits:
            src = Path(hits[0]).parent
            shutil.copytree(src, dest, dirs_exist_ok=True)
            print(f"[persist] restored {dest.name} from attached dataset {src}", flush=True)
            return (dest / marker).exists()
    api = _api(repo)
    if api is None:
        return False
    try:
        files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(path_in_repo + "/")]
        if not any(f.endswith("/" + marker) for f in files):
            return False
        from huggingface_hub import hf_hub_download

        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset", token=get_token())
            tgt = dest / f[len(path_in_repo) + 1:]
            tgt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, tgt)
        print(f"[persist] restored {path_in_repo} from {repo}", flush=True)
        return (dest / marker).exists()
    except Exception as exc:
        print(f"[persist] restore failed for {path_in_repo}: {type(exc).__name__}: {str(exc)[:150]}", flush=True)
        return False
