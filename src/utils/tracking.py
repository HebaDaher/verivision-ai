"""Lightweight, file-based experiment tracking.

Each run gets its own directory under ``experiments/`` containing the resolved
config, environment information, per-epoch metrics (CSV) and final metrics
(JSON). Nothing here invents numbers: it only writes what it is given.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(data), f, indent=2)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


class ExperimentTracker:
    """Writes config, environment, epoch history and final metrics for one run."""

    def __init__(self, root: str | Path, run_name: str) -> None:
        self.run_dir = Path(root) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._history_path = self.run_dir / "history.csv"
        self._fieldnames: list[str] | None = None
        self._start = time.time()

    def log_config(self, config: dict[str, Any], environment: dict[str, Any]) -> None:
        save_json(config, self.run_dir / "config.json")
        save_json(environment, self.run_dir / "environment.json")

    def log_epoch(self, metrics: dict[str, float]) -> None:
        row = {k: _to_jsonable(v) for k, v in metrics.items()}
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
            with self._history_path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self._fieldnames).writeheader()
        with self._history_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore").writerow(row)

    def log_final(self, metrics: dict[str, Any]) -> None:
        metrics = dict(metrics)
        metrics["wall_clock_seconds"] = round(time.time() - self._start, 2)
        save_json(metrics, self.run_dir / "final_metrics.json")
