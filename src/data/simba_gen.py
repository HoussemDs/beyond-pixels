import json
import os
import subprocess
import sys

SIMBA_ENV = "SIMBA_DIR"
DEFAULT_SCRIPT = "generate_dataset.py"
SETUP_HINT = (
    "SIMBA_DIR is not set or does not point to a directory. Setup:\n"
    "  git clone https://github.com/estanley16/SimBA /path/to/SimBA\n"
    "  export SIMBA_DIR=/path/to/SimBA\n"
    "Then install the SimBA requirements and rerun."
)


def _simba_dir():
    d = os.environ.get(SIMBA_ENV, "")
    if not d or not os.path.isdir(d):
        raise RuntimeError(SETUP_HINT)
    return os.path.abspath(d)


def generate_cell(cell_id, config, out_dir):
    """Run the SimBA generation script for one cell and return the cell output directory."""
    simba = _simba_dir()
    config = dict(config)
    script = config.pop("generator_script", DEFAULT_SCRIPT)
    script_path = os.path.join(simba, script)
    if not os.path.isfile(script_path):
        raise RuntimeError(
            f"SimBA generation script not found: {script_path}\n"
            f"Set generator_script in the config to the repo's script name.\n{SETUP_HINT}"
        )

    cell_dir = os.path.join(os.path.abspath(out_dir), cell_id)
    os.makedirs(cell_dir, exist_ok=True)
    config["cell_id"] = cell_id
    cfg_path = os.path.join(cell_dir, "generation_config.json")
    with open(cfg_path, "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)

    cmd = [sys.executable, script_path, "--config", cfg_path, "--out_dir", cell_dir]
    subprocess.run(cmd, cwd=simba, check=True)
    return cell_dir
