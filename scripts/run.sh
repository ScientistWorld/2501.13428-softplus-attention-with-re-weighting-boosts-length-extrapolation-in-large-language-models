#!/bin/bash
# Regenerate final scores from the existing scaled-down LSSAR and Softmax
# checkpoints after evaluation-code fixes. No training is performed here.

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

mkdir -p /home/user/logs /home/user/scoring

echo "=== Environment Check ==="
python3 - <<'PY'
import sys
import torch

print("Python:", sys.executable)
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
PY

if [ -f "/home/user/data/wikitext-103/valid_tokens.pt" ]; then
  VAL_TOKENS="/home/user/data/wikitext-103/valid_tokens.pt"
elif [ -f "/home/user/data/wikitext-103-smoke/valid_tokens.pt" ]; then
  VAL_TOKENS="/home/user/data/wikitext-103-smoke/valid_tokens.pt"
else
  echo "ERROR: No validation tokens found" >&2
  exit 1
fi

LSSAR_CKPT="/home/user/checkpoints/lssar_gpt2-s_b8_15000steps/lssar_best.pt"
SOFTMAX_CKPT="/home/user/checkpoints/softmax_gpt2-s_b8_10000steps/softmax_best.pt"

test -f "$LSSAR_CKPT"
test -f "$SOFTMAX_CKPT"

echo "=== Re-evaluating final checkpoints ==="
python3 /home/user/scripts/run_eval.py \
  --lssar_ckpt "$LSSAR_CKPT" \
  --softmax_ckpt "$SOFTMAX_CKPT" \
  --model_size "gpt2-s" \
  --seq_len 1024 \
  --eval_batches 16 \
  --passkey_trials 200 \
  --val_tokens "$VAL_TOKENS" \
  --output /home/user/scoring/scores.json \
  --lssar_scores /home/user/scoring/scores_lssar.json \
  --softmax_scores /home/user/scoring/scores_softmax.json \
  2>&1 | tee /home/user/logs/eval_final.log

python3 /home/user/validate.py --compare

echo "=== FINAL SCORES ==="
cat /home/user/scoring/scores.json
