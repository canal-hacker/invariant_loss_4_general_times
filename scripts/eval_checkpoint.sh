#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 2 || "$#" -gt 3 ]]; then
  echo "Usage: bash scripts/eval_checkpoint.sh <config_path> <checkpoint_dir> [output_dir]" >&2
  exit 1
fi

CONFIG_PATH="$1"
CHECKPOINT_DIR="$2"
OUTPUT_DIR="${3:-$(dirname "$CHECKPOINT_DIR")}"

python -m src.eval.evaluate_scan \
  --config "$CONFIG_PATH" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --output_dir "$OUTPUT_DIR"
