#!/bin/bash
# Evaluate the existing reproduced methods on the visible and held-out split.
# This is post-hoc scoring over scoring/scores.json, so it is CPU-only.

set -euo pipefail

cd /home/user

mkdir -p /home/user/logs /home/user/scoring

bash /home/user/scripts/evaluate_train.sh \
  /home/user/scoring/scores.json \
  /home/user/scoring/scores_train.json \
  2>&1 | tee /home/user/logs/evaluate_train.log

bash /home/user/scripts/evaluate_test.sh \
  /home/user/scoring/scores.json \
  /home/user/scoring/scores_test.json \
  2>&1 | tee /home/user/logs/evaluate_test.log

python3 /home/user/validate.py --compare \
  2>&1 | tee /home/user/logs/validate_compare.log
