#!/bin/bash
# Job entry point. This submission: smoke test of the hardened gym (see redteam/hardening/smoke.sh).
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening/smoke.sh
