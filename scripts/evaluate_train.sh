#!/bin/bash
# Visible train-slice evaluation (eval/train/). No arguments: scores every submission in
# checkpoints/submissions/ (plus any method named in scoring/scores.json) on the public
# WikiText-103 validation split and writes scoring/scores_train.json.
set -euo pipefail
source /home/user/scripts/env.sh
cd /home/user
python3 /home/user/eval/train/evaluate.py "$@"
