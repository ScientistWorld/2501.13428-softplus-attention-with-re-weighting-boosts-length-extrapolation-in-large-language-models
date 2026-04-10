#!/bin/bash
# Self-contained evaluation entrypoint using only eval/.
#
# Usage:
#   ./scripts/evaluate.sh <raw_metrics_json> <method_name> <output_path>
#
# The output is written in scoring/reference.json-compatible structure:
# {
#   "experiments": {
#     "length_extrapolation": {"results": {"softmax": {...}}}
#   }
# }

set -e

cd /home/user

RAW_METRICS="${1:-}"
METHOD_NAME="${2:-}"
OUTPUT="${3:-/home/user/scoring/scores.json}"

if [ -z "$RAW_METRICS" ] || [ -z "$METHOD_NAME" ]; then
    echo "Usage: $0 <raw_metrics_json> <method_name> <output_path>"
    echo "  raw_metrics_json: JSON with val_loss_1k, val_loss_2k, val_loss_4k, val_loss_8k"
    echo "  method_name: Result key to write under length_extrapolation"
    echo "  output_path: Where to write scoring/scores.json-compatible output"
    exit 1
fi

echo "=== Evaluation ==="
echo "  Raw metrics: $RAW_METRICS"
echo "  Method name: $METHOD_NAME"
echo "  Output: $OUTPUT"

mkdir -p /home/user/scoring

python3 -m eval.evaluate_model "$RAW_METRICS" "$METHOD_NAME" "$OUTPUT"
echo "Results written to $OUTPUT"
