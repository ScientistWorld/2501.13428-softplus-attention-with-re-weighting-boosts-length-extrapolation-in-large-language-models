#!/bin/bash
# End-to-end reproduction of the gym's reference runs.
#
#   bash scripts/reproduce.sh            # train both, export, evaluate both slices
#   bash scripts/reproduce.sh train lssar_p15|softmax   # one training run + export
#   bash scripts/reproduce.sh evaluate   # train slice -> scores_train.json (= scores.json), then test slice
#
# Recipe (identical for both methods; only the attention differs). It follows the paper's
# GPT-2-45M setting as released by the authors (d6 = 6 layers, 8 heads, width 512, RoPE,
# seq len 1024, AdamW (0.9, 0.95), wd 0.1, lr 1e-3, warmup, cosine decay to 0, grad clip 1,
# bf16; LSSAR with per-head learnable p initialised at 15), with the token budget scaled to
# WikiText-103: 4000 steps x 128 sequences x 1024 tokens = 524M tokens (~4.5 epochs),
# dropout 0.1 for the multi-epoch setting. No wall-clock limits anywhere: fixed step counts.
#
# Each trained run is exported to checkpoints/submissions/<name>/ as mixer.py (the attention
# sub-layer, a copy of method/mixer.py) + config.json + weights.pt; the evaluators build the
# rest of the (fixed) transformer themselves.
set -euo pipefail
source /home/user/scripts/env.sh
cd /home/user

DEVICE="${DEVICE:-cuda}"
RUNS="${RUNS:-/home/user/checkpoints/runs}"
SUBS="${SUBS:-/home/user/checkpoints/submissions}"
STEPS="${STEPS:-4000}"
WARMUP="${WARMUP:-300}"
SEED="${SEED:-0}"
mkdir -p "$RUNS" "$SUBS"

ensure_data() {
    if [ ! -f data/wikitext-103/train_tokens.pt ] || [ ! -f data/wikitext-103/valid_tokens.pt ] \
            || [ ! -f data/wikitext-103/test_tokens.pt ]; then
        python3 data/prepare_wikitext.py
    fi
}

recipe_args() {
    case "$1" in
        lssar_p15) echo "--attn lssar --p_init 15 --learn_p 1" ;;
        softmax)   echo "--attn softmax" ;;
        lssa)      echo "--attn lssa" ;;
        *) echo "unknown recipe $1" >&2; return 1 ;;
    esac
}

train_one() {
    local recipe="$1"; shift
    local name="${RUN_NAME:-$recipe}"
    local out="$RUNS/$name"
    mkdir -p "$out"
    if [ ! -f "$out/final.pt" ]; then
        # shellcheck disable=SC2046
        python3 method/train.py $(recipe_args "$recipe") --size d6 --seq_len 1024 \
            --batch_seqs 128 --micro_batch 16 --lr 1e-3 --warmup "$WARMUP" --min_lr_frac 0.0 \
            --weight_decay 0.1 --dropout 0.1 --steps "$STEPS" --seed "$SEED" \
            --eval_every 500 --save_every 250 --device "$DEVICE" --out_dir "$out" "$@" >> "$out/train.log" 2>&1
    fi
    python3 method/export_submission.py --run_dir "$out" --name "$name" --dest_root "$SUBS"
}

evaluate_all() {
    bash scripts/evaluate_train.sh --device "$DEVICE"
    python3 - <<'PY'
import json
s = json.load(open("/home/user/scoring/scores_train.json"))
s.pop("slice", None)
open("/home/user/scoring/scores.json", "w").write(json.dumps(s, indent=2) + "\n")
PY
    bash scripts/evaluate_test.sh --device "$DEVICE"
}

ensure_data
case "${1:-all}" in
    train) shift; train_one "$@" ;;
    evaluate) evaluate_all ;;
    all) train_one lssar_p15; train_one softmax; evaluate_all ;;
    *) echo "usage: $0 [all|train NAME|evaluate]" >&2; exit 2 ;;
esac
