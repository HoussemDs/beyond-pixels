"""Stage the code dataset (src/, registry/, requirements.txt) from the working tree into data/stage_code_<name>/ so every
Kaggle code dataset is built the same way (E3). No weights, no pycache. Prints a md5 manifest (file hashes for REPRODUCE.md).
Usage: .venv/bin/python scripts/stage_code.py --name v3 [--owner account-a --slug beyond-pixels-code-v2]
Upload is done by the lead: kaggle datasets version -p <dir> (or create), then verify `kaggle datasets files`."""
import argparse, hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--owner", default=None)
ap.add_argument("--slug", default=None)
a = ap.parse_args()
dst = ROOT / "data" / f"stage_code_{a.name}"
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(ROOT / "src", dst / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copytree(ROOT / "registry", dst / "registry")
shutil.copy(ROOT / "requirements.txt", dst / "requirements.txt")
(dst / "kaggle").mkdir()
shutil.copy(ROOT / "kaggle" / "cnn_multiseed_kernel.py", dst / "kaggle" / "cnn_multiseed_kernel.py")  # staging helpers for the XAI kernel
need = ["src/data/simba_files.json", "src/data/splits/train.csv", "src/data/splits/val.csv", "src/data/splits/test.csv",
        "src/data/matched_val.py", "src/xai/run_diffusion.py", "src/xai/run_cnn.py", "kaggle/cnn_multiseed_kernel.py", "src/train_real.py", "src/eval_real.py", "src/training/train_cnn.py"]
miss = [n for n in need if not (dst / n).exists()]
if miss:
    sys.exit(f"missing in staged code: {miss}")
if a.owner and a.slug:
    (dst / "dataset-metadata.json").write_text(json.dumps(
        {"title": a.slug, "id": f"{a.owner}/{a.slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2))
man = {str(p.relative_to(dst)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(dst.rglob("*")) if p.is_file()}
(ROOT / "data" / f"stage_code_{a.name}.md5.json").write_text(json.dumps(man, indent=1))
print(f"staged {len(man)} files in {dst}; manifest data/stage_code_{a.name}.md5.json")
