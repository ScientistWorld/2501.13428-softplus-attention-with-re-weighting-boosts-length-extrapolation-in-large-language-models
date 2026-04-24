#!/bin/bash
# Split evaluation job for the existing final raw metrics.
# Produces both visible-train and held-out-test score files without retraining.

set -euo pipefail

cd /home/user

mkdir -p /home/user/logs /home/user/scoring

bash /home/user/scripts/evaluate_train.sh \
  /home/user/scoring/scores.json \
  /home/user/scoring/scores_train.json \
  2>&1 | tee /home/user/logs/eval_train_slice.log

bash /home/user/scripts/evaluate_test.sh \
  /home/user/scoring/scores.json \
  /home/user/scoring/scores_test.json \
  2>&1 | tee /home/user/logs/eval_test_slice.log
