#!/bin/bash
# Submitted job: one combined check of the final hardening (evaluators and scoring only; saved
# checkpoints are re-scored, nothing is retrained). Restored to `bash scripts/reproduce.sh`
# (end-to-end reproduction of the reference) once the results are in.
set -euo pipefail
cd /home/user
bash redteam/hardening/v14_job.sh
