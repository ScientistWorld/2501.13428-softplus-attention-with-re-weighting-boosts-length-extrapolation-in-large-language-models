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

python3 /home/user/scripts/run_eval.py \
  --lssar_ckpt /home/user/checkpoints/lssar_gpt2-s_p15.0/lssar_best.pt \
  --softmax_ckpt /home/user/checkpoints/softmax_gpt2-s/softmax_best.pt \
  --model_size gpt2-s \
  --seq_len 1024 \
  --eval_batches 8 \
  --passkey_trials 100 \
  --output /home/user/scoring/scores.json

echo ""
echo "=== Reproduction Complete ==="
