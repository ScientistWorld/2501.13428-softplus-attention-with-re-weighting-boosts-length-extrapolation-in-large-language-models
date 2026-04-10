#!/bin/bash
# Train softmax GPT2-s with batch 8 for 10000 steps, then evaluate both LSSAR and softmax
# at all available checkpoints for comprehensive length extrapolation comparison.
#
# LSSAR checkpoint at step 14000 already exists.
# Need to train softmax gpt2-s b8 to ~10000 steps (~30 min).
# Then evaluate all best checkpoints for both models.

set -euo pipefail
cd /home/user

export PYTHONPATH="/home/user/environment/python/site-packages:${PYTHONPATH:-}"
export PATH="/home/user/environment/python/bin:${PATH}"
export HF_HOME="${HF_HOME:-/home/user/shared/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/shared/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/shared/hf_cache/datasets}"
export TORCH_HOME="${TORCH_HOME:-/home/user/shared/hf_cache/torch}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

source /home/user/scripts/bootstrap_python.sh

mkdir -p /home/user/logs /home/user/checkpoints /home/user/scoring

echo "=== Environment Check ==="
python3 - <<'PY'
import os, sys, torch
print("Python:", sys.executable)
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
    try:
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Memory: {mem_gb:.1f} GB")
    except Exception as e:
        print(f"Memory: (could not determine: {e})")
PY

# Determine data paths
if [ -f "/home/user/data/wikitext-103/valid_tokens.pt" ]; then
  VAL_TOKENS="/home/user/data/wikitext-103/valid_tokens.pt"
elif [ -f "/home/user/data/wikitext-103-smoke/valid_tokens.pt" ]; then
  VAL_TOKENS="/home/user/data/wikitext-103-smoke/valid_tokens.pt"
else
  echo "ERROR: No validation tokens found" >&2
  exit 1
fi
TRAIN_TOKENS="${TRAIN_TOKENS:-/home/user/data/wikitext-103/train_tokens.pt}"

echo "Train tokens: $TRAIN_TOKENS"
echo "Val tokens: $VAL_TOKENS"

# ============================================================
# TRAIN SOFTMAX GPT2-S with batch 8 for 10000 steps
# ============================================================
echo ""
echo "=== Training Softmax GPT2-s batch 8 for 10000 steps ==="

CKPT_DIR="/home/user/checkpoints/softmax_gpt2-s_b8_10000steps"
mkdir -p "$CKPT_DIR"

python3 -m method.train \
  --model_type "softmax" \
  --model_size "gpt2-s" \
  --p 15.0 \
  --seq_len 1024 \
  --batch_size 8 \
  --eval_batch_size 4 \
  --max_steps 10000 \
  --eval_every 200 \
  --save_every 1000 \
  --keep_last_step_checkpoints 0 \
  --eval_batches 8 \
  --lr 1e-4 \
  --warmup_steps 100 \
  --seed 42 \
  --train_tokens "$TRAIN_TOKENS" \
  --val_tokens "$VAL_TOKENS" \
  --checkpoint_dir "$CKPT_DIR" \
  --output_dir "$CKPT_DIR" \
  --save_optimizer_state \
  2>&1 | tee /home/user/logs/softmax_gpt2s_b8_10000steps.log

echo "Softmax training complete."
ls -la "$CKPT_DIR/"

# ============================================================
# COMPREHENSIVE EVALUATION: both models at multiple checkpoints
# ============================================================
echo ""
echo "=== Comprehensive Evaluation ==="

python3 /home/user/scripts/run_eval.py \
  --lssar_ckpt "/home/user/checkpoints/lssar_gpt2-s_b8_15000steps/lssar_best.pt" \
  --softmax_ckpt "$CKPT_DIR/softmax_best.pt" \
  --model_size "gpt2-s" \
  --seq_len 1024 \
  --eval_batches 16 \
  --passkey_trials 200 \
  --val_tokens "$VAL_TOKENS" \
  --output /home/user/scoring/scores.json \
  --lssar_scores /home/user/scoring/scores_lssar.json \
  --softmax_scores /home/user/scoring/scores_softmax.json \
  2>&1 | tee /home/user/logs/eval_final.log

echo ""
echo "=== FINAL SCORES ==="
cat /home/user/scoring/scores.json

echo ""
echo "=== DONE ==="