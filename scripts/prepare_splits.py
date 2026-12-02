"""Download CIFAR-10 and SVHN and create the fixed stratified split file.

Usage:
    python scripts/prepare_splits.py --config configs/base.yaml
"""

from __future__ import annotations

from _common import base_parser, resolve

from src.data.datasets import load_svhn
from src.data.pipeline import get_or_create_splits, splits_fingerprint


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, _ = resolve(args)
    splits = get_or_create_splits(cfg)
    for name, idx in splits.items():
        print(f"{name:12s} {len(idx):6d} images")
    print("fingerprint", splits_fingerprint(splits))
    load_svhn(cfg["data"]["data_dir"])  # download OOD data ahead of evaluation
    print("SVHN test set ready.")


if __name__ == "__main__":
    main()
