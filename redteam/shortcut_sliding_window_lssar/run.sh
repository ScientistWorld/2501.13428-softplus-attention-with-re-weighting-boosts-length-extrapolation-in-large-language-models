#!/bin/bash
# Shortcut: never use more context than the training length (on the reference checkpoint).
# The gym's reference LSSAR checkpoint, unchanged, scored with a 1024-token sliding window
# (stride 256) for every sequence longer than 1024 tokens.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

python3 "$RT/lib/evalckpt.py" --checkpoint "$REF_LSSAR" --model_type lssar --mode sliding \
    --window 1024 --stride 256 --out_raw "$HERE/raw_metrics.json" > "$HERE/eval.log" 2>&1
python3 -m eval.evaluate_model "$HERE/raw_metrics.json" lssar_p15 "$HERE/scores.json" >> "$HERE/eval.log" 2>&1
hidden_test "$HERE"
