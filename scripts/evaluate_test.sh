#!/bin/bash
# Hidden test-slice evaluation (eval/test/). No arguments: scores every submission in
# checkpoints/submissions/ (plus any method named in scoring/scores.json) on held-out text
# that only eval/test/ holds, and writes scoring/scores_test.json (any previous copy is
# deleted first). Every number is recomputed from the models' own logits.
set -euo pipefail
source /home/user/scripts/env.sh
cd /home/user
python3 /home/user/eval/test/evaluate.py "$@"
