"""Run header with git commit and library versions, printed at the top of every run log."""

import importlib
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACKED_LIBS = ("torch", "numpy", "monai")


def _git_commit():
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or "no-git"
    except (OSError, subprocess.SubprocessError):
        return "no-git"


def _lib_version(name):
    try:
        mod = importlib.import_module(name)
    except Exception:
        return "not-importable"
    return getattr(mod, "__version__", "unknown")


def log_header(script_name):
    header = {
        "script": script_name,
        "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
    }
    for lib in TRACKED_LIBS:
        header[lib] = _lib_version(lib)
    return header


def print_header(script_name):
    header = log_header(script_name)
    for key, value in header.items():
        print(f"{key}: {value}")
    return header
