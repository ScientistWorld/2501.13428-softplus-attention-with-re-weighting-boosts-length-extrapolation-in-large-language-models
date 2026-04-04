#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

echo "=== GPU Info ==="
python3 -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Devices:', torch.cuda.device_count())"

echo ""
echo "=== Running LSSAR Training and Evaluation ==="

# Train LSSAR model (smaller model for iteration)
MODEL_TYPE="lssar"
MODEL_SIZE="gpt2-s"
P=15.0
SEQ_LEN=1024
BATCH_SIZE=4
MAX_STEPS=1500
LR=1e-4

CKPT_DIR="/home/user/checkpoints/lssar_${MODEL_SIZE}_p${P}"
mkdir -p "$CKPT_DIR"

echo "Training LSSAR ($MODEL_TYPE, $MODEL_SIZE, p=$P)..."
python3 -m method.train \
    --model_type="$MODEL_TYPE" \
    --model_size="$MODEL_SIZE" \
    --p="$P" \
    --seq_len="$SEQ_LEN" \
    --batch_size="$BATCH_SIZE" \
    --max_steps="$MAX_STEPS" \
    --eval_every=200 \
    --save_every=500 \
    --lr="$LR" \
    --data="tiiuae/falcon-refinedweb" \
    --seed=42 \
    --checkpoint_dir="$CKPT_DIR" \
    --output_dir="$CKPT_DIR" \
    2>&1 | tee "$CKPT_DIR/train.log"

# Find best checkpoint
BEST_CKPT=$(ls -t "$CKPT_DIR"/*_best.pt 2>/dev/null | head -1 || ls -t "$CKPT_DIR"/*.pt 2>/dev/null | head -1)
echo "Best checkpoint: $BEST_CKPT"

# Evaluate
if [ -n "$BEST_CKPT" ] && [ -f "$BEST_CKPT" ]; then
    echo "Running evaluation..."
    bash scripts/evaluate.sh "$BEST_CKPT" "$MODEL_TYPE" "/home/user/scoring/scores_lssar.json"
fi

echo ""
echo "=== Training and Evaluation Complete ==="
