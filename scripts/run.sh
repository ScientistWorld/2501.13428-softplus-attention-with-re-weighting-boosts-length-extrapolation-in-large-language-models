#!/bin/bash
# Job entry point. This submission: the hardening main job (reference + baseline from
# scripts/reproduce.sh, variants and shortcuts scored through the new hidden test).
# Afterwards this file is restored to `bash scripts/reproduce.sh`.
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening/main_job.sh
