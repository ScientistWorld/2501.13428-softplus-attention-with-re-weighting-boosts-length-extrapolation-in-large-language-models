#!/bin/bash
# Job entry point. This submission: re-score every saved model with the final evaluators
# (redteam/hardening/rescore_job.sh). Afterwards this file is restored to the reproduction.
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening/rescore_job.sh
