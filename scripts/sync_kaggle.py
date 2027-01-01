"""Download every COMPLETE beyond-pixels-* kernel output that is not on disk yet, then rebuild the manifest and the bootstrap.
  .venv/bin/python scripts/sync_kaggle.py [--dry-run] [--no-analysis]
Local folder = outputs/kaggle/<account>/<slug without 'beyond-pixels-'>. Existing non-empty folders are never touched.
Kernels that are not COMPLETE (running, queued, error, cancelled) are only listed. Tokens go only through KAGGLE_API_TOKEN."""
import argparse, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACC = {"account-a": "~/.kaggle/access_token.account-a", "account-b": "~/.kaggle/access_token"}
ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--no-analysis", action="store_true")
a = ap.parse_args()
for user, tok in ACC.items():
    env = dict(os.environ, KAGGLE_API_TOKEN=Path(tok).expanduser().read_text().strip())
    out = subprocess.run(["kaggle", "kernels", "list", "--mine", "--page-size", "100", "-v"], env=env, capture_output=True, text=True).stdout
    refs = sorted({m for m in re.findall(rf"{user}/(beyond-pixels-[\w-]+)", out)})
    for slug in refs:
        short = slug.replace("beyond-pixels-", "", 1)
        dst = ROOT / "outputs" / "kaggle" / user / short
        if dst.is_dir() and any(dst.iterdir()):
            continue
        st = subprocess.run(["kaggle", "kernels", "status", f"{user}/{slug}"], env=env, capture_output=True, text=True).stdout
        status = re.sub(r".*KernelWorkerStatus\.", "", st.strip().splitlines()[-1]).strip('" ') if st.strip() else "?"
        print(f"{user:16s} {short:40s} {status}", flush=True)
        if status == "COMPLETE" and not a.dry_run:
            dst.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["kaggle", "kernels", "output", f"{user}/{slug}", "-p", str(dst)], env=env, capture_output=True, text=True)
            print("   downloaded" if r.returncode == 0 else f"   FAILED {r.stderr[-200:]}", flush=True)
if not a.dry_run and not a.no_analysis:
    py = str(ROOT / ".venv" / "bin" / "python")
    for s in ("build_manifest.py", "run_bootstrap.py"):
        subprocess.run([py, str(ROOT / "scripts" / s)], cwd=ROOT)
