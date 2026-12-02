"""Shared command-line helpers for the scripts in this folder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import apply_overrides, load_config  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="Path to a YAML config in configs/")
    p.add_argument("--seed", type=int, default=None, help="Run a single seed instead of all in the config")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override config values")
    return p


def resolve(args: argparse.Namespace) -> tuple[dict, list[int]]:
    cfg = apply_overrides(load_config(args.config), args.set)
    seeds = [args.seed] if args.seed is not None else list(cfg.get("seeds", [0]))
    return cfg, seeds


def run_name(cfg: dict, seed: int) -> str:
    return f"{cfg['model']['name']}_seed{seed}"


def run_dir(cfg: dict, seed: int) -> Path:
    return Path(cfg["output_dir"]) / run_name(cfg, seed)
