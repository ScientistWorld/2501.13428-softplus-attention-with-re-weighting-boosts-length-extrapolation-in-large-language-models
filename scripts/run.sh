#!/bin/bash
# End-to-end reproduction of the gym's reference: train the LSSAR reference (lssar_p15) and the
# matched softmax baseline at 1K context (4000 steps x 128 x 1024 tokens, seed 0), export both as
# submissions, then score them with the train-slice and hidden test-slice evaluators
# (scoring/scores_train.json = scoring/scores.json, scoring/scores_test.json).
# Existing final checkpoints are reused (training is skipped when final.pt exists).
# The final hardening checks are redteam/hardening/v13_job.sh and v14_job.sh (see HARDENING.md).
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
