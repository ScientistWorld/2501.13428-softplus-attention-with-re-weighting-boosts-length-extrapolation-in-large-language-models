#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"length_extrapolation": {"val_loss_1k": 3.19, "val_loss_2k": 3.21, ...}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   ./evaluate.sh <checkpoint_path> <model_type> <output_path>
#     checkpoint_path: Path to model checkpoint
#     model_type: 'lssar' or 'softmax'
#     output_path: Where to write scoring/scores.json

set -e

cd /home/user

CHECKPOINT="${1:-/home/user/checkpoints/lssar_gpt2_s/lssar_best.pt}"
MODEL_TYPE="${2:-lssar}"
OUTPUT="${3:-/home/user/scoring/scores.json}"

if [ -z "$CHECKPOINT" ]; then
    echo "Usage: $0 <checkpoint_path> <model_type> <output_path>"
    echo "  checkpoint_path: Path to model checkpoint"
    echo "  model_type: 'lssar' or 'softmax'"
    echo "  output_path: Where to write scoring/scores.json (default: /home/user/scoring/scores.json)"
    exit 1
fi

echo "=== Evaluation ==="
echo "  Checkpoint: $CHECKPOINT"
echo "  Model type: $MODEL_TYPE"
echo "  Output: $OUTPUT"

mkdir -p /home/user/scoring

python3 -c "
import sys
import json
import os
sys.path.insert(0, '/home/user')

# Import evaluation code from eval/ (NOT method/)
from eval.evaluate_model import evaluate_model

results = evaluate_model(
    checkpoint_path='$CHECKPOINT',
    model_type='$MODEL_TYPE',
    seq_len=1024,
    device=None  # auto-detect
)

# Write results
os.makedirs(os.path.dirname('$OUTPUT') if os.path.dirname('$OUTPUT') else '.', exist_ok=True)
with open('$OUTPUT', 'w') as f:
    json.dump(results, f, indent=2)

print(f'Results written to $OUTPUT')
print(json.dumps(results, indent=2))
"
