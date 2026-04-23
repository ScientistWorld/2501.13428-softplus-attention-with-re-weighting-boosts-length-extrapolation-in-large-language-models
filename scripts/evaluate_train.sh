#!/bin/bash
# Visible train-slice evaluation entrypoint using only eval/train/.
# Enumerates all methods from scoring/scores.json and produces scores_train.json.
#
# Usage:
#   ./scripts/evaluate_train.sh [raw_metrics_json] [output_path]
#
# Reads raw metrics from /home/user/scoring/scores.json and produces
# train-slice scores for all methods found.

set -e

cd /home/user

RAW_METRICS="${1:-/home/user/scoring/scores.json}"
OUTPUT="${2:-/home/user/scoring/scores_train.json}"

echo "=== Train-slice Evaluation ==="
echo "  Raw metrics: $RAW_METRICS"
echo "  Output: $OUTPUT"

mkdir -p /home/user/scoring

# Run the train slice scorer on the raw metrics
# The scorer will extract train metrics (1k, 4k) from all methods in the file
python3 -m eval.train.score_slice "$RAW_METRICS" "$OUTPUT"
echo "Train-slice results written to $OUTPUT"
