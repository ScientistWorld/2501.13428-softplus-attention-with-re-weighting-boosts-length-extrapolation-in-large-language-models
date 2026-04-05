#!/bin/bash
# Run the baseline (Softmax attention with RoPE).
#
# Usage:
#   bash scripts/baseline.sh
#
# Trains GPT-2 with standard Softmax attention for comparison.

set -e

cd /home/user

# Use local HF cache to avoid GPFS space issues
export HF_HOME="/home/user/data/hf_cache"
export HF_DATASETS_CACHE="/home/user/data/hf_cache/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

MODEL_TYPE="softmax"
MODEL_SIZE="gpt2-s"  # Smaller model for faster iteration
SEQ_LEN=1024
BATCH_SIZE=4
MAX_STEPS=2000
EVAL_EVERY=200
SAVE_EVERY=500
LR=1e-4
DATA="tiiuae/falcon-refinedweb"
SEED=42

CKPT_DIR="/home/user/checkpoints/softmax_${MODEL_SIZE}"
mkdir -p "$CKPT_DIR"

echo "=========================================="
echo "Training Softmax Baseline"
echo "=========================================="
echo "Model: $MODEL_TYPE / $MODEL_SIZE"
echo "seq_len: $SEQ_LEN"
echo "batch_size: $BATCH_SIZE, max_steps: $MAX_STEPS"
echo "lr: $LR, data: $DATA"
echo "checkpoint_dir: $CKPT_DIR"
echo "=========================================="

# Run training
python3 -m method.train \
    --model_type="$MODEL_TYPE" \
    --model_size="$MODEL_SIZE" \
    --seq_len="$SEQ_LEN" \
    --batch_size="$BATCH_SIZE" \
    --max_steps="$MAX_STEPS" \
    --eval_every="$EVAL_EVERY" \
    --save_every="$SAVE_EVERY" \
    --lr="$LR" \
    --data="$DATA" \
    --seed="$SEED" \
    --checkpoint_dir="$CKPT_DIR" \
    --output_dir="$CKPT_DIR"

# Find best checkpoint
BEST_CKPT=$(ls -t "$CKPT_DIR"/softmax_best.pt 2>/dev/null || ls -t "$CKPT_DIR"/*_best.pt 2>/dev/null | head -1)
if [ -z "$BEST_CKPT" ]; then
    BEST_CKPT=$(ls -t "$CKPT_DIR"/*.pt 2>/dev/null | head -1)
fi

echo ""
echo "Best checkpoint: $BEST_CKPT"

# Evaluate
if [ -n "$BEST_CKPT" ]; then
    echo "Running evaluation..."
    bash scripts/evaluate.sh "$BEST_CKPT" "$MODEL_TYPE" "/home/user/scoring/scores_softmax.json"
fi

echo ""
echo "=== Softmax Baseline Training Complete ==="
