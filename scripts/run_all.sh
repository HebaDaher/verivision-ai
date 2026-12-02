#!/usr/bin/env bash
# Runs the full VeriVision AI experiment pipeline end to end (used on a Colab T4 GPU).
#
# Usage: bash scripts/run_all.sh [seeds...]      (default seeds: 0 1 2)
#
# Order: tests -> data and splits -> smoke test -> for each seed: train + evaluate
# both models, then analyse (summary tables and figures are refreshed after every
# seed, so partial runs still leave usable results) -> Grad-CAM examples after seed 0.
set -uo pipefail
cd "$(dirname "$0")/.."
SEEDS="${*:-0 1 2}"
MODELS="custom_cnn resnet18"

echo "== tests"; python -m pytest -q 2>&1 | tail -3
echo "== data"; python scripts/prepare_splits.py --config configs/base.yaml || exit 1

echo "== smoke test (not a research result)"
python scripts/train.py --config configs/smoke.yaml \
  && python scripts/evaluate.py --config configs/smoke.yaml \
  && python scripts/analyze.py --config configs/smoke.yaml --results-dir results/smoke || exit 1
echo "SMOKE_DONE"

for s in $SEEDS; do
  for m in $MODELS; do
    echo "== train $m seed $s"; python scripts/train.py --config "configs/$m.yaml" --seed "$s" || exit 1
    echo "== evaluate $m seed $s"; python scripts/evaluate.py --config "configs/$m.yaml" --seed "$s" || exit 1
  done
  for m in $MODELS; do python scripts/analyze.py --config "configs/$m.yaml" || exit 1; done
  if [ "$s" = "0" ]; then
    for m in $MODELS; do python scripts/gradcam_examples.py --config "configs/$m.yaml" --seed 0 || exit 1; done
  fi
  echo "SEED_DONE $s"
done
echo "ALL_DONE"
