#!/bin/bash
# Job entry point. This submission: hardening verification (redteam/hardening/verify_job.sh):
# the reference and baseline re-exported and re-scored alone with the final evaluators, then
# variants, shortcuts and probes. No training except a short shortcut fine-tune.
# Afterwards this file is restored to the end-to-end reproduction (scripts/reproduce.sh).
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening/verify_job.sh
