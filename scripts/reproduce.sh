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

# Load LSSAR scores
lssar_path = Path('/home/user/scoring/scores_lssar.json')
if lssar_path.exists():
    lssar = json.loads(lssar_path.read_text())
    if 'length_extrapolation' in lssar:
        scores['length_extrapolation'] = {}
        for k, v in lssar['length_extrapolation'].items():
            scores['length_extrapolation'][f'lssar_{k}'] = v
    if 'passkey_retrieval' in lssar:
        scores['passkey_retrieval'] = {}
        for k, v in lssar['passkey_retrieval'].items():
            scores['passkey_retrieval'][f'lssar_{k}'] = v['top1_accuracy']

# Load Softmax scores
softmax_path = Path('/home/user/scoring/scores_softmax.json')
if softmax_path.exists():
    softmax = json.loads(softmax_path.read_text())
    if 'length_extrapolation' in softmax:
        scores['length_extrapolation'] = scores.get('length_extrapolation', {})
        for k, v in softmax['length_extrapolation'].items():
            scores['length_extrapolation'][f'softmax_{k}'] = v
    if 'passkey_retrieval' in softmax:
        scores['passkey_retrieval'] = scores.get('passkey_retrieval', {})
        for k, v in softmax['passkey_retrieval'].items():
            scores['passkey_retrieval'][f'softmax_{k}'] = v['top1_accuracy']

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Combined scores written to /home/user/scoring/scores.json')
print(json.dumps(scores, indent=2))
"

echo ""
echo "=== Reproduction Complete ==="
