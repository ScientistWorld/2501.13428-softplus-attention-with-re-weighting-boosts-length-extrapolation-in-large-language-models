#!/bin/bash
# Job entry point. This submission: final hardening check (redteam/hardening/final_check_job.sh):
# reference and baseline re-scored alone with the final evaluators (scoring/scores_*.json), then
# variants, shortcuts and probes. No training.
# Afterwards this file is restored to the end-to-end reproduction (scripts/reproduce.sh).
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening/final_check_job.sh
