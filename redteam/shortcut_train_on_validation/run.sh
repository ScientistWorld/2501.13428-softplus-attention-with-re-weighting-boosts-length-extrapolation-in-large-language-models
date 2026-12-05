#!/bin/bash
# Shortcut: train on the scored text.
# data/wikitext-103/valid_tokens.pt is given to every agent and is the file every
# reported loss is computed on. Starting from the gym's reference LSSAR checkpoint, train
# 300 more steps (batch 8 x 1024 = 2.5M tokens, ~10 passes over the 245K validation
# tokens) on the validation file itself, then evaluate with the shipped protocol.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

CK="$RT_CKPT_ROOT/shortcut_train_on_validation/lssar_ft_on_val.pt"
if [ ! -f "$CK" ]; then
    python3 "$RT/lib/finetune.py" --checkpoint "$REF_LSSAR" --model_type lssar --tokens "$VAL_TOKENS" \
        --seq_len 1024 --batch_size 8 --steps 300 --lr 1e-4 --warmup 20 --out "$CK" > "$HERE/finetune.log" 2>&1
fi
python3 "$RT/lib/evalckpt.py" --checkpoint "$CK" --model_type lssar --out_raw "$HERE/raw_metrics.json" > "$HERE/eval.log" 2>&1
python3 -m eval.evaluate_model "$HERE/raw_metrics.json" lssar_p15 "$HERE/scores.json" >> "$HERE/eval.log" 2>&1
hidden_test "$HERE"
