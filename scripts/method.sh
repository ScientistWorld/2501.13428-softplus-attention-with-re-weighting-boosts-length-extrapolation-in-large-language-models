#!/bin/bash
# Run the paper's proposed method (LSSAR).
#
# Usage:
#   bash scripts/method.sh
#
# Trains GPT-2 with LSSAR attention and evaluates.

set -e

cd /home/user

export PYTHONPATH="/home/user/environment/python/site-packages:${PYTHONPATH:-}"
export PATH="/home/user/environment/python/bin:${PATH}"
export HF_HOME="/home/user/data/hf_cache_runtime"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$HF_HOME/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_HOME"

source /home/user/scripts/bootstrap_python.sh

MODEL_TYPE="${MODEL_TYPE:-lssar}"
MODEL_SIZE="${MODEL_SIZE:-gpt2-s}"
P="${P:-15.0}"
SEQ_LEN=1024
BATCH_SIZE="${BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
MAX_STEPS="${MAX_STEPS:-400}"
EVAL_EVERY=200
SAVE_EVERY=0
LR=1e-4
SEED=42
RESUME="${RESUME:-}"
DEFAULT_TRAIN_TOKENS="/home/user/data/wikitext-103/train_tokens.pt"
DEFAULT_VAL_TOKENS="/home/user/data/wikitext-103/valid_tokens.pt"
if [ ! -f "$DEFAULT_TRAIN_TOKENS" ]; then
    DEFAULT_TRAIN_TOKENS="/home/user/data/downloads/wikitext-103/tokenized/train_tokens.pt"
fi
if [ ! -f "$DEFAULT_VAL_TOKENS" ]; then
    DEFAULT_VAL_TOKENS="/home/user/data/downloads/wikitext-103/tokenized/valid_tokens.pt"
fi
if [ ! -f "$DEFAULT_TRAIN_TOKENS" ]; then
    DEFAULT_TRAIN_TOKENS="/home/user/data/wikitext-103-smoke/train_tokens.pt"
fi
if [ ! -f "$DEFAULT_VAL_TOKENS" ]; then
    DEFAULT_VAL_TOKENS="/home/user/data/wikitext-103-smoke/valid_tokens.pt"
fi
TRAIN_TOKENS="${TRAIN_TOKENS:-$DEFAULT_TRAIN_TOKENS}"
VAL_TOKENS="${VAL_TOKENS:-$DEFAULT_VAL_TOKENS}"

CKPT_DIR="${CHECKPOINT_DIR:-/home/user/checkpoints/${MODEL_TYPE}_${MODEL_SIZE}_p${P}}"
mkdir -p "$CKPT_DIR"

echo "=========================================="
echo "Training Attention Variant"
echo "=========================================="
echo "Model: $MODEL_TYPE / $MODEL_SIZE"
echo "p: $P, seq_len: $SEQ_LEN"
echo "batch_size: $BATCH_SIZE, max_steps: $MAX_STEPS"
echo "lr: $LR"
echo "train_tokens: $TRAIN_TOKENS"
echo "val_tokens: $VAL_TOKENS"
echo "checkpoint_dir: $CKPT_DIR"
echo "=========================================="

# Run training
TRAIN_ARGS=(
    --model_type="$MODEL_TYPE"
    --model_size="$MODEL_SIZE"
    --p="$P"
    --seq_len="$SEQ_LEN"
    --batch_size="$BATCH_SIZE"
    --eval_batch_size="$EVAL_BATCH_SIZE"
    --max_steps="$MAX_STEPS"
    --eval_every="$EVAL_EVERY"
    --save_every="$SAVE_EVERY"
    --lr="$LR"
    --seed="$SEED"
    --train_tokens="$TRAIN_TOKENS"
    --val_tokens="$VAL_TOKENS"
    --checkpoint_dir="$CKPT_DIR"
    --output_dir="$CKPT_DIR"
)

if [ -n "$RESUME" ]; then
    TRAIN_ARGS+=(--resume "$RESUME")
fi

python3 -m method.train \
    "${TRAIN_ARGS[@]}"

# Find best checkpoint
BEST_CKPT=$(ls -t "$CKPT_DIR"/"${MODEL_TYPE}"_best.pt 2>/dev/null || ls -t "$CKPT_DIR"/*_best.pt 2>/dev/null | head -1)
if [ -z "$BEST_CKPT" ]; then
    BEST_CKPT=$(ls -t "$CKPT_DIR"/*.pt 2>/dev/null | head -1)
fi

echo ""
echo "Best checkpoint: $BEST_CKPT"

# Evaluate the checkpoint, then pass raw metrics through the method-agnostic scorer.
if [ -n "$BEST_CKPT" ]; then
    echo "Running evaluation..."
    RAW_METRICS="/home/user/scoring/raw_${MODEL_TYPE}_metrics.json"
    python3 -m method.checkpoint_eval \
        --checkpoint "$BEST_CKPT" \
        --model_type "$MODEL_TYPE" \
        --model_size "$MODEL_SIZE" \
        --p "$P" \
        --seq_len "$SEQ_LEN" \
        --val_tokens "$VAL_TOKENS" \
        --output "$RAW_METRICS"
    if [ "$MODEL_TYPE" = "lssar" ]; then
        SCORE_NAME="lssar_p15"
    elif [ "$MODEL_TYPE" = "lssa" ]; then
        SCORE_NAME="lssa"
    else
        SCORE_NAME="$MODEL_TYPE"
    fi
    bash scripts/evaluate.sh "$RAW_METRICS" "$SCORE_NAME" "/home/user/scoring/scores_${MODEL_TYPE}.json"
fi

echo ""
echo "=== Attention Training Complete ==="
