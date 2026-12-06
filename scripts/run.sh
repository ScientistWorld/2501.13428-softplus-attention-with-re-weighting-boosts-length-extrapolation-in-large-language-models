#!/bin/bash
# Job entry point. This submission: final hardening check (redteam/hardening/final_job.sh):
# new fixed-backbone/mixer interface, long_range_recall experiment and far-recall gate; the
# reference and baseline re-exported and re-scored alone, then variants/shortcuts. No training.
# Afterwards this file is restored to the end-to-end reproduction (scripts/reproduce.sh).
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening/final_job.sh
