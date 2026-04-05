#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user

set -e

cd /home/user

echo "=========================================="
echo "LSSAR Paper Reproduction"
echo "=========================================="

# Run baseline first
echo ""
echo ">>> Running Softmax Baseline >>>"
bash scripts/baseline.sh

# Run LSSAR method
echo ""
echo ">>> Running LSSAR Method >>>"
bash scripts/method.sh

# Combine results
echo ""
echo "=== Generating Combined Scores ==="
python3 -c "
import json
from pathlib import Path

scores = {}

# LSSAR model name in scores (extract p value from checkpoint dir)
LSSAR_METHOD = 'lssar_p15'
SOFTMAX_METHOD = 'softmax'

# Load LSSAR scores
lssar_path = Path('/home/user/scoring/scores_lssar.json')
if lssar_path.exists():
    lssar = json.loads(lssar_path.read_text())
    for exp_name, metrics in lssar.items():
        if exp_name.startswith('_'):
            continue
        if exp_name not in scores:
            scores[exp_name] = {}
        scores[exp_name][LSSAR_METHOD] = metrics

# Load Softmax scores
softmax_path = Path('/home/user/scoring/scores_softmax.json')
if softmax_path.exists():
    softmax = json.loads(softmax_path.read_text())
    for exp_name, metrics in softmax.items():
        if exp_name.startswith('_'):
            continue
        if exp_name not in scores:
            scores[exp_name] = {}
        scores[exp_name][SOFTMAX_METHOD] = metrics

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Combined scores written to /home/user/scoring/scores.json')
print(json.dumps(scores, indent=2))
"

echo ""
echo "=== Reproduction Complete ==="
