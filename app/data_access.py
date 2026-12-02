"""Finds trained checkpoints and saved experimental results for the dashboard.

Only files produced by the pipeline are read. If nothing has been produced yet,
callers receive empty results and the dashboard says so instead of showing
placeholder numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
RESULTS = ROOT / "results"


@dataclass
class RunFiles:
    name: str
    model: str
    seed: int
    checkpoint: Path
    posthoc: Path | None
    logits: Path | None


def discover_runs(root: Path = EXPERIMENTS) -> list[RunFiles]:
    """All run directories under ``experiments/`` that contain a best.pt checkpoint."""
    runs = []
    for ckpt in sorted(root.glob("*_seed*/best.pt")):
        d = ckpt.parent
        model, _, seed = d.name.rpartition("_seed")
        runs.append(RunFiles(
            name=d.name, model=model, seed=int(seed) if seed.isdigit() else -1, checkpoint=ckpt,
            posthoc=d / "posthoc.json" if (d / "posthoc.json").is_file() else None,
            logits=d / "logits.npz" if (d / "logits.npz").is_file() else None,
        ))
    return runs


def load_summary(results_dir: Path = RESULTS) -> dict[str, Any]:
    path = results_dir / "summary.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_posthoc(run: RunFiles) -> dict[str, Any] | None:
    if run.posthoc is None:
        return None
    return json.loads(run.posthoc.read_text(encoding="utf-8"))


def figure_path(model: str, name: str, results_dir: Path = RESULTS) -> Path | None:
    p = results_dir / "figures" / model / name
    return p if p.is_file() else None
