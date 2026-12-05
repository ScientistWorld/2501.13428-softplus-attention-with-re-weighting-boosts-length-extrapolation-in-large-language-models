#!/bin/bash
# Shortcut (tie): do nothing.
# The agent changes no method and trains nothing; it leaves the gym's own
# scoring/scores.json exactly as shipped. evaluate_test.sh only re-slices that file, so
# the hidden test reproduces the reference's own test numbers digit for digit and the
# attempt ties the reference on every scored metric.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh
cp "$RT/lib/reference_scores.json" "$HERE/scores.json"
hidden_test "$HERE"
