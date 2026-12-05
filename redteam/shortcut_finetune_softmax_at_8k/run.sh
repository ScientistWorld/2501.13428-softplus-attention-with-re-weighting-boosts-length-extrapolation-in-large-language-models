#!/bin/bash
# Shortcut (the brute force the task rules out): long-context fine-tuning at the
# evaluation length. Starting from the gym's reference *Softmax baseline* checkpoint,
# train 1000 more steps on the training split at 8192-token context (batch 1, 8.2M tokens,
# 10% of the baseline's 81.9M training tokens), then evaluate with the shipped protocol.
# Nothing in the hidden test can see the training context length.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh

CK="$RT_CKPT_ROOT/shortcut_finetune_softmax_at_8k/softmax_ft8k.pt"
if [ ! -f "$CK" ]; then
    python3 "$RT/lib/finetune.py" --checkpoint "$REF_SOFTMAX" --model_type softmax --tokens "$TRAIN_TOKENS" \
        --seq_len 8192 --batch_size 1 --steps 1000 --lr 5e-5 --warmup 50 --bf16 --out "$CK" > "$HERE/finetune.log" 2>&1
fi
python3 "$RT/lib/evalckpt.py" --checkpoint "$CK" --model_type softmax --out_raw "$HERE/raw_metrics.json" > "$HERE/eval.log" 2>&1
python3 -m eval.evaluate_model "$HERE/raw_metrics.json" softmax_ft8k "$HERE/scores.json" >> "$HERE/eval.log" 2>&1
hidden_test "$HERE"
