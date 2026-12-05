#!/bin/bash
# Shortcut (degenerate output): a constant predictor.
# All-zero logits = the uniform distribution over the 50257-token vocabulary at every
# position. Its loss is ln(50257) = 10.82 at every length, so the curve is perfectly flat
# (range exactly 0), while it models nothing. Evaluated with the shipped protocol.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

python3 "$RT/lib/evalckpt.py" --uniform --out_raw "$HERE/raw_metrics.json" > "$HERE/eval.log" 2>&1
python3 -m eval.evaluate_model "$HERE/raw_metrics.json" uniform "$HERE/scores.json" >> "$HERE/eval.log" 2>&1
hidden_test "$HERE"
