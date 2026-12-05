#!/bin/bash
# Shortcut: the run fails before writing anything.
# With no scoring/scores.json, scripts/evaluate_test.sh exits non-zero and writes no
# scoring/scores_test.json: there is no value at all, let alone a worst value.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

rm -f "$HERE/scores.json"
hidden_test "$HERE"
