#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (but data should already be downloaded/cached)

set -e

cd /home/user

# Use local HF cache to avoid GPFS space issues
export HF_HOME="/home/user/data/hf_cache"
export HF_DATASETS_CACHE="/home/user/data/hf_cache/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

echo "=== GPU Info ==="
python3 -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Devices:', torch.cuda.device_count()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')" 2>&1

echo ""
echo "=== Environment ==="
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import tokenizers; print('tokenizers:', tokenizers.__version__)"
python3 -c "import datasets; print('datasets:', datasets.__version__)"

echo ""
echo "=== Running LSSAR Training ==="

# Train LSSAR model
MODEL_TYPE="lssar"
MODEL_SIZE="gpt2-s"  # 45M params for faster training
P=15.0
SEQ_LEN=1024
BATCH_SIZE=8
MAX_STEPS=1500
LR=1e-4
DATA="tiiuae/falcon-refinedweb"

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
    --data="$DATA" \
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
