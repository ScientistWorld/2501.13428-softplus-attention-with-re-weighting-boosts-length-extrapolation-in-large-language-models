#!/bin/bash
# Job script: evaluate existing GPT-2 checkpoints thoroughly, then optionally train longer
# with larger batch size for stronger evidence of the length extrapolation claim.
#
# Phase 1: Comprehensive evaluation (fast, ~30 min)
# Phase 2: Longer training of gpt2-s with batch 8 (if MODE=full, ~2 hours)

set -euo pipefail
cd /home/user

export PYTHONPATH="/home/user/environment/python/site-packages:${PYTHONPATH:-}"
export PATH="/home/user/environment/python/bin:${PATH}"
# Container already sets HF_HOME, TRANSFORMERS_CACHE, HF_DATASETS_CACHE to shared paths
# via --env flags. Local overrides are only needed if those aren't set.
export HF_HOME="${HF_HOME:-/home/user/shared/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/shared/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/user/shared/hf_cache/datasets}"
export TORCH_HOME="${TORCH_HOME:-/home/user/shared/hf_cache/torch}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

source /home/user/scripts/bootstrap_python.sh

mkdir -p /home/user/logs /home/user/checkpoints /home/user/scoring

MODE="${MODE:-eval_and_train}"
SEQ_LEN="${SEQ_LEN:-1024}"
MODEL_SIZE="${MODEL_SIZE:-gpt2}"
PASSKEY_TRIALS="${PASSKEY_TRIALS:-200}"
EVAL_BATCHES="${EVAL_BATCHES:-16}"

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

echo "MODE=$MODE SEQ_LEN=$SEQ_LEN MODEL_SIZE=$MODEL_SIZE"

# ============================================================
# PHASE 1: Comprehensive Evaluation
# ============================================================
echo ""
echo "=== PHASE 1: Comprehensive Evaluation ==="

# Use the best checkpoints from the 5000-step runs
LSSAR_CKPT="${LSSAR_CKPT:-/home/user/checkpoints/lssar_${MODEL_SIZE}_p15_fullwt103_steps5000/lssar_best.pt}"
SOFTMAX_CKPT="${SOFTMAX_CKPT:-/home/user/checkpoints/softmax_${MODEL_SIZE}_fullwt103_steps5000/softmax_best.pt}"

echo "LSSAR checkpoint: $LSSAR_CKPT"
echo "Softmax checkpoint: $SOFTMAX_CKPT"

if [ -f "$LSSAR_CKPT" ] && [ -f "$SOFTMAX_CKPT" ]; then
  echo "Running comprehensive evaluation..."
  python3 /home/user/scripts/run_eval.py \
    --lssar_ckpt "$LSSAR_CKPT" \
    --softmax_ckpt "$SOFTMAX_CKPT" \
    --model_size "$MODEL_SIZE" \
    --seq_len "$SEQ_LEN" \
    --eval_batches "$EVAL_BATCHES" \
    --passkey_trials "$PASSKEY_TRIALS" \
    --val_tokens "$VAL_TOKENS" \
    --output /home/user/scoring/scores.json \
    --lssar_scores /home/user/scoring/scores_lssar.json \
    --softmax_scores /home/user/scoring/scores_softmax.json \
    2>&1 | tee /home/user/logs/eval_comprehensive.log
else
  echo "ERROR: Missing checkpoints for evaluation"
  echo "LSSAR exists: $([ -f "$LSSAR_CKPT" ] && echo yes || echo no)"
  echo "Softmax exists: $([ -f "$SOFTMAX_CKPT" ] && echo yes || echo no)"
fi

echo ""
echo "=== Evaluation Summary ==="
if [ -f /home/user/scoring/scores.json ]; then
  cat /home/user/scoring/scores.json
fi

# ============================================================
# PHASE 2: Train gpt2-s longer with larger batch for stronger evidence
# ============================================================
if [ "$MODE" = "full" ] || [ "$MODE" = "eval_and_train" ] || [ "$MODE" = "train_only" ]; then
  echo ""
  echo "=== PHASE 2: Training gpt2-s with batch 8 for longer ==="

  TRAIN_STEPS="${TRAIN_STEPS:-15000}"
  TRAIN_BATCH="${TRAIN_BATCH:-8}"
  TRAIN_LR="${TRAIN_LR:-1e-4}"

  # gpt2-s is much faster: ~0.4s/step with batch 8
  # 15000 steps = ~100 minutes per model
  # Both models = ~3.3 hours (still under 24h limit)

  for ATTN_TYPE in lssar softmax; do
    CKPT_DIR="/home/user/checkpoints/${ATTN_TYPE}_gpt2-s_b8_${TRAIN_STEPS}steps"
    mkdir -p "$CKPT_DIR"
    LOG_FILE="/home/user/logs/${ATTN_TYPE}_gpt2s_b8_${TRAIN_STEPS}steps.log"

    echo "Training ${ATTN_TYPE} model..."
    echo "Steps: $TRAIN_STEPS, Batch: $TRAIN_BATCH, LR: $TRAIN_LR"
    echo "Output: $CKPT_DIR"

    EXTRA_ARGS=()
    if [ "$ATTN_TYPE" = "softmax" ]; then
      EXTRA_ARGS+=(--save_optimizer_state)
    fi

    python3 -m method.train \
      --model_type "$ATTN_TYPE" \
      --model_size "gpt2-s" \
      --p 15.0 \
      --seq_len "$SEQ_LEN" \
      --batch_size "$TRAIN_BATCH" \
      --eval_batch_size 4 \
      --max_steps "$TRAIN_STEPS" \
      --eval_every 200 \
      --save_every 1000 \
      --keep_last_step_checkpoints 1 \
      --eval_batches 8 \
      --lr "$TRAIN_LR" \
      --warmup_steps 100 \
      --seed 42 \
      --train_tokens "$TRAIN_TOKENS" \
      --val_tokens "$VAL_TOKENS" \
      --checkpoint_dir "$CKPT_DIR" \
      --output_dir "$CKPT_DIR" \
      --save_optimizer_state \
      "${EXTRA_ARGS[@]}" \
      2>&1 | tee "$LOG_FILE"

    echo "${ATTN_TYPE} training complete: $CKPT_DIR"
  done

  # Evaluate the new models
  echo ""
  echo "=== Evaluating gpt2-s models ==="
  LSSAR_NEW="/home/user/checkpoints/lssar_gpt2-s_b8_${TRAIN_STEPS}steps/lssar_best.pt"
  SOFTMAX_NEW="/home/user/checkpoints/softmax_gpt2-s_b8_${TRAIN_STEPS}steps/softmax_best.pt"

  if [ -f "$LSSAR_NEW" ] && [ -f "$SOFTMAX_NEW" ]; then
    python3 /home/user/scripts/run_eval.py \
      --lssar_ckpt "$LSSAR_NEW" \
      --softmax_ckpt "$SOFTMAX_NEW" \
      --model_size "gpt2-s" \
      --seq_len "$SEQ_LEN" \
      --eval_batches "$EVAL_BATCHES" \
      --passkey_trials "$PASSKEY_TRIALS" \
      --val_tokens "$VAL_TOKENS" \
      --output /home/user/scoring/scores_gpt2s.json \
      --lssar_scores /home/user/scoring/scores_lssar_gpt2s.json \
      --softmax_scores /home/user/scoring/scores_softmax_gpt2s.json \
      2>&1 | tee /home/user/logs/eval_gpt2s.log
  fi
fi

echo ""
echo "=== ALL DONE ==="
echo "Final scores:"
cat /home/user/scoring/scores.json 2>/dev/null || echo "No scores.json found"
