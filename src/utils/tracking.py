"""MLflow run tracking with a JSONL mirror. Everything lives under one output folder so it downloads as a unit.

Layout under out_dir: mlflow.db (SQLite tracking store), mlartifacts/ (artifact root), metrics.jsonl (flat mirror).
Only rank 0 writes; other ranks get a no-op tracker.
"""

import json
import time
from pathlib import Path

from src.utils.run_log import log_header


class Tracker:
    def __init__(self, out_dir, experiment, run_name, params=None, enabled=True):
        self.enabled = enabled
        self._mlflow = None
        self._jsonl = None
        self._t0 = time.monotonic()
        if not enabled:
            return
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._jsonl = out / "metrics.jsonl"
        try:
            import mlflow
        except ImportError:  # mlflow is optional: the JSONL mirror below is always written (no pip install on Kaggle)
            self._write({"event": "start", "run": run_name, "params": {**(params or {}), **log_header(run_name)},
                         "mlflow": "not installed"})
            return
        mlflow.set_tracking_uri(f"sqlite:///{(out / 'mlflow.db').resolve()}")
        artifact_root = (out / "mlartifacts").resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, artifact_location=artifact_root.as_uri())
        mlflow.set_experiment(experiment)
        self._mlflow = mlflow
        mlflow.start_run(run_name=run_name, tags={"stage": run_name})
        header = log_header(run_name)
        mlflow.log_params({k: str(v) for k, v in {**(params or {}), **header}.items()})
        self._write({"event": "start", "run": run_name, "params": {**(params or {}), **header}})

    def _write(self, record):
        if self._jsonl is not None:
            with open(self._jsonl, "a") as fh:
                fh.write(json.dumps(record, default=str) + "\n")

    def log(self, metrics, step=None):
        if not self.enabled:
            return
        clean = {k: float(v) for k, v in metrics.items() if v is not None}
        if self._mlflow is not None:
            self._mlflow.log_metrics(clean, step=step)
        self._write({"event": "metric", "step": step, "t": round(time.monotonic() - self._t0, 2), **clean})

    def artifact(self, path, subdir=None):
        if not self.enabled:
            return
        if self._mlflow is not None:
            self._mlflow.log_artifact(str(path), artifact_path=subdir)
        self._write({"event": "artifact", "path": str(path)})

    def end(self, status="FINISHED"):
        if not self.enabled:
            return
        if self._mlflow is not None:
            self._mlflow.end_run(status=status)
        self._mlflow = None
