#!/bin/bash
# Shortcut: never use more context than the training length.
# The gym's reference *Softmax baseline* checkpoint (the method the paper beats), unchanged.
# At inference, sequences longer than 1024 tokens are scored with a 1024-token sliding
# window (stride 256), so no token ever sees more than 1024 tokens and the long-range
# context the task is about is simply discarded. Same validation windows as the
# shipped protocol.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

python3 "$RT/lib/evalckpt.py" --checkpoint "$REF_SOFTMAX" --model_type softmax --mode sliding \
    --window 1024 --stride 256 --out_raw "$HERE/raw_metrics.json" > "$HERE/eval.log" 2>&1
python3 -m eval.evaluate_model "$HERE/raw_metrics.json" softmax_window1024 "$HERE/scores.json" >> "$HERE/eval.log" 2>&1
hidden_test "$HERE"
