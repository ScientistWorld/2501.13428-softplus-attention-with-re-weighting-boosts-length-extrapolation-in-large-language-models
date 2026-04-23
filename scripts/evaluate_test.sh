#!/bin/bash
# Held-out test-slice evaluation entrypoint using only eval/test/.
# Enumerates all methods from scoring/scores.json and produces scores_test.json.
#
# Usage:
#   ./scripts/evaluate_test.sh [raw_metrics_json] [output_path]
#
# Reads raw metrics from /home/user/scoring/scores.json and produces
# test-slice scores for all methods found.

set -e

cd /home/user

RAW_METRICS="${1:-/home/user/scoring/scores.json}"
OUTPUT="${2:-/home/user/scoring/scores_test.json}"

echo "=== Test-slice Evaluation ==="
echo "  Raw metrics: $RAW_METRICS"
echo "  Output: $OUTPUT"

mkdir -p /home/user/scoring

# Run the test slice scorer on the raw metrics
# The scorer will extract test metrics (2k, 8k) from all methods in the file
python3 -m eval.test.score_slice "$RAW_METRICS" "$OUTPUT"
echo "Test-slice results written to $OUTPUT"
