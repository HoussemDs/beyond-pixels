"""Read and write the cell registry, the shared record of cell owners, status and GPU hours."""

import json
import os
from pathlib import Path

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "registry" / "cell_registry.json"


def load_registry(path=REGISTRY_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_registry(reg, path=REGISTRY_PATH):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _find(reg, cell_id):
    for cell in reg["cells"]:
        if cell["cell_id"] == cell_id:
            return cell
    raise KeyError(f"cell_id not in registry: {cell_id}")


def update_cell(cell_id, path=REGISTRY_PATH, **fields):
    reg = load_registry(path)
    cell = _find(reg, cell_id)
    cell.update(fields)
    save_registry(reg, path)
    return cell


def add_gpu_hours(cell_id, hours, path=REGISTRY_PATH):
    if hours < 0:
        raise ValueError("hours must be non-negative")
    reg = load_registry(path)
    cell = _find(reg, cell_id)
    cell["gpu_hours"] = round(float(cell.get("gpu_hours", 0)) + float(hours), 4)
    save_registry(reg, path)
    return cell["gpu_hours"]
