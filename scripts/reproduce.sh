#!/bin/bash
# End-to-end reproduction entrypoint.
#
# Assumes:
# - dependencies installed in the compute container
# - data downloaded via scripts/download.sh on an internet-enabled node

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

echo "=========================================="
echo "LSSAR Paper Reproduction"
echo "=========================================="

bash scripts/baseline.sh
bash scripts/method.sh

# Find the most recent best checkpoints
LSSAR_CKPT=$(ls -t /home/user/checkpoints/lssar_*_b8_*/lssar_best.pt 2>/dev/null | head -1 || ls -t /home/user/checkpoints/lssar_*_p15*/lssar_best.pt 2>/dev/null | head -1)
SOFTMAX_CKPT=$(ls -t /home/user/checkpoints/softmax_*_b8_*/softmax_best.pt 2>/dev/null | head -1 || ls -t /home/user/checkpoints/softmax_gpt2-s/softmax_best.pt 2>/dev/null | head -1)

if [ -z "$LSSAR_CKPT" ] || [ -z "$SOFTMAX_CKPT" ]; then
    echo "ERROR: Checkpoints not found!"
    echo "  LSSAR: $LSSAR_CKPT"
    echo "  Softmax: $SOFTMAX_CKPT"
    exit 1
fi

echo "LSSAR checkpoint: $LSSAR_CKPT"
echo "Softmax checkpoint: $SOFTMAX_CKPT"

python3 /home/user/scripts/run_eval.py \
  --lssar_ckpt "$LSSAR_CKPT" \
  --softmax_ckpt "$SOFTMAX_CKPT" \
  --model_size gpt2-s \
  --seq_len 1024 \
  --eval_batches 8 \
  --passkey_trials 100 \
  --val_tokens /home/user/data/downloads/wikitext-103/tokenized/valid_tokens.pt \
  --output /home/user/scoring/scores.json

echo ""
echo "=== Reproduction Complete ==="
