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

RAW_LSSAR="/home/user/scoring/raw_lssar_metrics.json"
RAW_SOFTMAX="/home/user/scoring/raw_softmax_metrics.json"
TMP_LSSAR="/home/user/scoring/reproduce_lssar_scores.json"
TMP_SOFTMAX="/home/user/scoring/reproduce_softmax_scores.json"

python3 -m method.checkpoint_eval \
  --checkpoint "$LSSAR_CKPT" \
  --model_type lssar \
  --model_size gpt2-s \
  --p 15.0 \
  --seq_len 1024 \
  --eval_batches 8 \
  --val_tokens /home/user/data/downloads/wikitext-103/tokenized/valid_tokens.pt \
  --output "$RAW_LSSAR"

python3 -m method.checkpoint_eval \
  --checkpoint "$SOFTMAX_CKPT" \
  --model_type softmax \
  --model_size gpt2-s \
  --seq_len 1024 \
  --eval_batches 8 \
  --val_tokens /home/user/data/downloads/wikitext-103/tokenized/valid_tokens.pt \
  --output "$RAW_SOFTMAX"

bash scripts/evaluate.sh "$RAW_LSSAR" "lssar_p15" "$TMP_LSSAR"
bash scripts/evaluate.sh "$RAW_SOFTMAX" "softmax" "$TMP_SOFTMAX"

python3 - <<'PY'
import json
from pathlib import Path

lssar = json.loads(Path("/home/user/scoring/reproduce_lssar_scores.json").read_text())
softmax = json.loads(Path("/home/user/scoring/reproduce_softmax_scores.json").read_text())

merged = {
    "experiments": {
        "length_extrapolation": {
            "results": {}
        }
    }
}
merged["experiments"]["length_extrapolation"]["results"].update(
    lssar["experiments"]["length_extrapolation"]["results"]
)
merged["experiments"]["length_extrapolation"]["results"].update(
    softmax["experiments"]["length_extrapolation"]["results"]
)

Path("/home/user/scoring/scores.json").write_text(json.dumps(merged, indent=2) + "\n")
print(json.dumps(merged, indent=2))
PY

echo ""
echo "=== Reproduction Complete ==="
