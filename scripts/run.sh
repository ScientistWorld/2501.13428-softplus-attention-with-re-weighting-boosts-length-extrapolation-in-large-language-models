#!/bin/bash
# Submitted job: one combined check of the last hardening changes (evaluator only; saved
# checkpoints are re-scored, nothing is retrained). Restored to `bash scripts/reproduce.sh`
# (end-to-end reproduction of the reference) once the results have been inspected.
set -euo pipefail
cd /home/user
bash redteam/hardening/last_job.sh
