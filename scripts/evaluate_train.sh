#!/bin/bash
# Visible train-slice evaluation entrypoint using only eval/train/.
#
# Usage:
#   ./scripts/evaluate_train.sh <raw_metrics_json> <method_name> <output_path>

set -e

cd /home/user

RAW_METRICS="${1:-}"
METHOD_NAME="${2:-}"
OUTPUT="${3:-/home/user/scoring/scores_train.json}"

if [ -z "$RAW_METRICS" ] || [ -z "$METHOD_NAME" ]; then
    echo "Usage: $0 <raw_metrics_json> <method_name> <output_path>"
    echo "  raw_metrics_json: JSON with val_loss_1k, val_loss_2k, val_loss_4k, val_loss_8k"
    echo "  method_name: Result key to write under length_extrapolation"
    echo "  output_path: Where to write scoring/scores_train.json-compatible output"
    exit 1
fi

echo "=== Train-slice Evaluation ==="
echo "  Raw metrics: $RAW_METRICS"
echo "  Method name: $METHOD_NAME"
echo "  Output: $OUTPUT"

mkdir -p /home/user/scoring

python3 /home/user/eval/train/score_slice.py "$RAW_METRICS" "$METHOD_NAME" "$OUTPUT"
echo "Train-slice results written to $OUTPUT"
