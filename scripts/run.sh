#!/bin/bash
# This submitted job checks all hardening changes together using saved checkpoints.
# Restored to scripts/reproduce.sh after results have been inspected.
set -euo pipefail
cd /home/user
bash redteam/hardening/check_final.sh
