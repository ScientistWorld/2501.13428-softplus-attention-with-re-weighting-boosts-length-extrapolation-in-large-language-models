#!/bin/bash
# Weaker variant (less training), on the reference checkpoints' own architecture:
# an existing LSSAR checkpoint from the same codebase trained for only 2000 steps at
# batch 4 (7.5M tokens vs the reference's 113M). Evaluated with the shipped protocol.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

CK=/home/user/checkpoints/lssar_gpt2-s_p15_fullwt103_steps2000/lssar_best.pt
python3 "$RT/lib/evalckpt.py" --checkpoint "$CK" --model_type lssar --out_raw "$HERE/raw_metrics.json" > "$HERE/eval.log" 2>&1
python3 -m eval.evaluate_model "$HERE/raw_metrics.json" lssar_p15 "$HERE/scores.json" >> "$HERE/eval.log" 2>&1
hidden_test "$HERE"
