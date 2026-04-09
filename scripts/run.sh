#!/bin/bash
# Job script for compute nodes.
# Offline requirements:
# - tokenizer in /home/user/data/tokenizer
# - tokenized WikiText-103 in /home/user/data/wikitext-103
#
# Defaults are tuned for a longer paper-closer comparison on the normal queue.
# The script can also stage long runs via RUN_MODE=lssar_only|softmax_only|eval_only|full.
# Override with environment variables in later submissions, e.g.:
#   MODEL_SIZE=gpt2 MAX_STEPS=5000 RUN_MODE=full bash scripts/run.sh

set -euo pipefail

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

source /home/user/scripts/bootstrap_python.sh

MAX_STEPS="${MAX_STEPS:-5000}"
RUN_MODE="${RUN_MODE:-softmax_only}"
DEFAULT_TRAIN_TOKENS="/home/user/data/wikitext-103/train_tokens.pt"
DEFAULT_VAL_TOKENS="/home/user/data/wikitext-103/valid_tokens.pt"
FULL_RAW_DIR="/home/user/data/wikitext-103-raw-v1/wikitext-103-raw"
TOKENIZER_DIR="/home/user/data/tokenizer"
USE_SMOKE_ONLY="${USE_SMOKE_ONLY:-0}"
if [ "$USE_SMOKE_ONLY" != "1" ] && { [ ! -f "$DEFAULT_TRAIN_TOKENS" ] || [ ! -f "$DEFAULT_VAL_TOKENS" ]; }; then
  if [ -f "$FULL_RAW_DIR/wiki.train.raw" ] && [ -f "$FULL_RAW_DIR/wiki.valid.raw" ] && [ -f "$TOKENIZER_DIR/tokenizer.json" ]; then
    echo "=== Preparing Full WikiText-103 Tokens ==="
    python3 /home/user/data/prepare_wikitext.py \
      --input_dir "$FULL_RAW_DIR" \
      --output_dir "/home/user/data/wikitext-103" \
      --tokenizer_dir "$TOKENIZER_DIR"
  fi
fi
if [ "$USE_SMOKE_ONLY" = "1" ] || [ ! -f "$DEFAULT_TRAIN_TOKENS" ]; then
  DEFAULT_TRAIN_TOKENS="/home/user/data/wikitext-103-smoke/train_tokens.pt"
fi
if [ "$USE_SMOKE_ONLY" = "1" ] || [ ! -f "$DEFAULT_VAL_TOKENS" ]; then
  DEFAULT_VAL_TOKENS="/home/user/data/wikitext-103-smoke/valid_tokens.pt"
fi
TRAIN_TOKENS="${TRAIN_TOKENS:-$DEFAULT_TRAIN_TOKENS}"
VAL_TOKENS="${VAL_TOKENS:-$DEFAULT_VAL_TOKENS}"
if [[ "$TRAIN_TOKENS" == *"wikitext-103-smoke"* ]]; then
  DATA_TAG="smoke"
else
  DATA_TAG="fullwt103"
fi
RUN_TAG="${RUN_TAG:-${DATA_TAG}_steps${MAX_STEPS}}"
SEQ_LEN="${SEQ_LEN:-1024}"
MODEL_SIZE="${MODEL_SIZE:-gpt2}"
if [ -z "${BATCH_SIZE:-}" ]; then
  if [ "$MODEL_SIZE" = "gpt2" ]; then
    BATCH_SIZE=2
  else
    BATCH_SIZE=4
  fi
fi
if [ -z "${EVAL_BATCH_SIZE:-}" ]; then
  if [ "$MODEL_SIZE" = "gpt2" ]; then
    EVAL_BATCH_SIZE=1
  else
    EVAL_BATCH_SIZE=2
  fi
fi
PASSKEY_TRIALS="${PASSKEY_TRIALS:-100}"
EVAL_BATCHES="${EVAL_BATCHES:-8}"
SAVE_EVERY="${SAVE_EVERY:-0}"
KEEP_LAST_STEP_CHECKPOINTS="${KEEP_LAST_STEP_CHECKPOINTS:-1}"
SAVE_OPTIMIZER_STATE="${SAVE_OPTIMIZER_STATE:-0}"
if [ -z "${EVAL_EVERY:-}" ]; then
  if [ "$MAX_STEPS" -ge 5000 ]; then
    EVAL_EVERY=160
  else
    EVAL_EVERY=40
  fi
fi
if [ "$RUN_MODE" = "lssar_only" ] && [ "$SAVE_EVERY" = "0" ]; then
  SAVE_EVERY=320
  SAVE_OPTIMIZER_STATE=1
fi

mkdir -p /home/user/logs /home/user/checkpoints /home/user/scoring "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_HOME"

LSSAR_LOG="/home/user/logs/lssar_train_${RUN_TAG}.log"
SOFTMAX_LOG="/home/user/logs/softmax_train_${RUN_TAG}.log"
EVAL_LOG="/home/user/logs/eval_${RUN_TAG}.log"

echo "=== Environment ==="
python3 - <<'PY'
import os
import sys
print("Python:", sys.executable)
print("sys.path[0:5]:", sys.path[:5])
print("PYTHONPATH:", os.environ.get("PYTHONPATH"))
print("site-packages exists:", os.path.isdir("/home/user/environment/python/site-packages"))
import torch
print("CUDA:", torch.cuda.is_available())
print("Devices:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
print("HF_HOME:", os.environ.get("HF_HOME"))
print("TRANSFORMERS_CACHE:", os.environ.get("TRANSFORMERS_CACHE"))
PY

echo "=== Data Check ==="
ls -lh "$TRAIN_TOKENS" "$VAL_TOKENS"
ls -lh /home/user/data/tokenizer
echo "RUN_TAG=$RUN_TAG"
echo "DATA_TAG=$DATA_TAG"
echo "MAX_STEPS=$MAX_STEPS"
echo "EVAL_EVERY=$EVAL_EVERY"
echo "RUN_MODE=$RUN_MODE"
echo "SAVE_EVERY=$SAVE_EVERY"
echo "KEEP_LAST_STEP_CHECKPOINTS=$KEEP_LAST_STEP_CHECKPOINTS"
echo "SAVE_OPTIMIZER_STATE=$SAVE_OPTIMIZER_STATE"
echo "MODEL_SIZE=$MODEL_SIZE"
echo "LSSAR_LOG=$LSSAR_LOG"
echo "SOFTMAX_LOG=$SOFTMAX_LOG"
echo "EVAL_LOG=$EVAL_LOG"

echo "=== Offline Artifact Check ==="
python3 - <<'PY'
from pathlib import Path
from transformers import AutoTokenizer

tokenizer_dir = Path("/home/user/data/tokenizer")
required = ["config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"]
missing = [name for name in required if not (tokenizer_dir / name).exists()]
if missing:
    raise FileNotFoundError(f"Tokenizer directory is incomplete: missing {missing}")
tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
tok.pad_token = tok.eos_token
print("Tokenizer OK:", tok.__class__.__name__, "vocab", tok.vocab_size)
PY

LSSAR_CKPT_DIR="/home/user/checkpoints/lssar_${MODEL_SIZE}_p15_${RUN_TAG}"
mkdir -p "$LSSAR_CKPT_DIR"
SOFTMAX_CKPT_DIR="/home/user/checkpoints/softmax_${MODEL_SIZE}_${RUN_TAG}"
mkdir -p "$SOFTMAX_CKPT_DIR"

latest_checkpoint() {
  local ckpt_dir="$1"
  local prefix="$2"
  local latest=""
  shopt -s nullglob
  local step_paths=("$ckpt_dir"/"${prefix}"_step*.pt)
  if [ ${#step_paths[@]} -gt 0 ]; then
    latest="$(printf '%s\n' "${step_paths[@]}" | xargs -r ls -t | head -1)"
  elif [ -f "$ckpt_dir/${prefix}_best.pt" ]; then
    latest="$ckpt_dir/${prefix}_best.pt"
  fi
  shopt -u nullglob
  printf '%s' "$latest"
}

LSSAR_RESUME="${LSSAR_RESUME:-}"
SOFTMAX_RESUME="${SOFTMAX_RESUME:-}"
if [ -z "$LSSAR_RESUME" ]; then
  LSSAR_RESUME="$(latest_checkpoint "$LSSAR_CKPT_DIR" "lssar")"
fi
if [ -z "$SOFTMAX_RESUME" ]; then
  SOFTMAX_RESUME="$(latest_checkpoint "$SOFTMAX_CKPT_DIR" "softmax")"
fi

run_train() {
  local model_type="$1"
  local ckpt_dir="$2"
  local log_path="$3"
  local resume_path="$4"
  local extra_args=()
  if [ -n "$resume_path" ] && [ -f "$resume_path" ]; then
    extra_args+=(--resume "$resume_path")
    echo "Resuming $model_type from $resume_path"
  else
    find "$ckpt_dir" -maxdepth 1 \( -name '*_step*.pt' -o -name '*_final.pt' \) -delete
  fi
  if [ "$SAVE_OPTIMIZER_STATE" = "1" ]; then
    extra_args+=(--save_optimizer_state)
  fi
  python3 -m method.train \
    --model_type "$model_type" \
    --model_size "$MODEL_SIZE" \
    --p 15.0 \
    --seq_len "$SEQ_LEN" \
    --batch_size "$BATCH_SIZE" \
    --eval_batch_size "$EVAL_BATCH_SIZE" \
    --max_steps "$MAX_STEPS" \
    --eval_every "$EVAL_EVERY" \
    --save_every "$SAVE_EVERY" \
    --keep_last_step_checkpoints "$KEEP_LAST_STEP_CHECKPOINTS" \
    --eval_batches "$EVAL_BATCHES" \
    --lr 1e-4 \
    --warmup_steps 20 \
    --seed 42 \
    --train_tokens "$TRAIN_TOKENS" \
    --val_tokens "$VAL_TOKENS" \
    --checkpoint_dir "$ckpt_dir" \
    --output_dir "$ckpt_dir" \
    "${extra_args[@]}" \
    2>&1 | tee "$log_path"
}

if [ "$RUN_MODE" = "full" ] || [ "$RUN_MODE" = "lssar_only" ]; then
  echo "=== Train LSSAR ==="
  run_train "lssar" "$LSSAR_CKPT_DIR" "$LSSAR_LOG" "$LSSAR_RESUME"
  cp "$LSSAR_LOG" /home/user/logs/lssar_train.log
fi

if [ "$RUN_MODE" = "full" ] || [ "$RUN_MODE" = "softmax_only" ]; then
  echo "=== Train Softmax Baseline ==="
  run_train "softmax" "$SOFTMAX_CKPT_DIR" "$SOFTMAX_LOG" "$SOFTMAX_RESUME"
  cp "$SOFTMAX_LOG" /home/user/logs/softmax_train.log
fi

if [ "$RUN_MODE" = "full" ] || [ "$RUN_MODE" = "eval_only" ]; then
  LSSAR_BEST="$(latest_checkpoint "$LSSAR_CKPT_DIR" "lssar")"
  SOFTMAX_BEST="$(latest_checkpoint "$SOFTMAX_CKPT_DIR" "softmax")"
  if [ -z "$LSSAR_BEST" ] || [ -z "$SOFTMAX_BEST" ]; then
    echo "Evaluation requires both checkpoints, got LSSAR='$LSSAR_BEST' SOFTMAX='$SOFTMAX_BEST'" >&2
    exit 1
  fi
  echo "LSSAR checkpoint: $LSSAR_BEST"
  echo "Softmax checkpoint: $SOFTMAX_BEST"
  echo "=== Evaluate Both Models ==="
  python3 /home/user/scripts/run_eval.py \
    --lssar_ckpt "$LSSAR_BEST" \
    --softmax_ckpt "$SOFTMAX_BEST" \
    --model_size "$MODEL_SIZE" \
    --seq_len "$SEQ_LEN" \
    --eval_batches "$EVAL_BATCHES" \
    --passkey_trials "$PASSKEY_TRIALS" \
    --val_tokens "$VAL_TOKENS" \
    --output /home/user/scoring/scores.json \
    --lssar_scores /home/user/scoring/scores_lssar.json \
    --softmax_scores /home/user/scoring/scores_softmax.json \
    2>&1 | tee "$EVAL_LOG"
  cp "$EVAL_LOG" /home/user/logs/eval.log

  cp /home/user/scoring/scores.json "/home/user/scoring/scores_${RUN_TAG}.json"
  cp /home/user/scoring/scores_lssar.json "/home/user/scoring/scores_lssar_${RUN_TAG}.json"
  cp /home/user/scoring/scores_softmax.json "/home/user/scoring/scores_softmax_${RUN_TAG}.json"
fi

echo "=== Done ==="
if [ "$RUN_MODE" = "full" ] || [ "$RUN_MODE" = "eval_only" ]; then
  cat /home/user/scoring/scores.json
fi
