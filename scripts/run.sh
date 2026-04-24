#!/bin/bash
# Train a matched softmax/LSSA/LSSAR ablation under the current GPT-2+RoPE backbone.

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
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_HOME"

source /home/user/scripts/bootstrap_python.sh

mkdir -p /home/user/logs /home/user/scoring

TRAIN_TOKENS="/home/user/data/wikitext-103/train_tokens.pt"
VAL_TOKENS="/home/user/data/wikitext-103/valid_tokens.pt"
test -f "$TRAIN_TOKENS"
test -f "$VAL_TOKENS"

MODEL_SIZE="gpt2-s"
BATCH_SIZE=8
EVAL_BATCH_SIZE=4
MAX_STEPS=5000
P=15.0

run_variant() {
  local model_type="$1"
  local ckpt_dir="$2"
  local log_file="$3"

  MODEL_TYPE="$model_type" \
  MODEL_SIZE="$MODEL_SIZE" \
  BATCH_SIZE="$BATCH_SIZE" \
  EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE" \
  MAX_STEPS="$MAX_STEPS" \
  P="$P" \
  TRAIN_TOKENS="$TRAIN_TOKENS" \
  VAL_TOKENS="$VAL_TOKENS" \
  CHECKPOINT_DIR="$ckpt_dir" \
  bash /home/user/scripts/method.sh 2>&1 | tee "$log_file"
}

echo "=== Running matched 45M ablation ==="
run_variant "softmax" "/home/user/checkpoints/softmax_gpt2-s_layernorm_steps5000" "/home/user/logs/softmax_gpt2-s_layernorm_steps5000.log"
run_variant "lssa" "/home/user/checkpoints/lssa_gpt2-s_layernorm_steps5000" "/home/user/logs/lssa_gpt2-s_layernorm_steps5000.log"
run_variant "lssar" "/home/user/checkpoints/lssar_gpt2-s_layernorm_steps5000" "/home/user/logs/lssar_gpt2-s_layernorm_steps5000.log"

python3 - <<'PY'
import json
from pathlib import Path

score_paths = {
    "softmax": Path("/home/user/scoring/scores_softmax.json"),
    "lssa": Path("/home/user/scoring/scores_lssa.json"),
    "lssar_p15": Path("/home/user/scoring/scores_lssar.json"),
}

combined = {
    "experiments": {
        "length_extrapolation": {
            "results": {}
        }
    }
}

for method_name, path in score_paths.items():
    payload = json.loads(path.read_text())
    results = payload.get("experiments", {}).get("length_extrapolation", {}).get("results", {})
    combined["experiments"]["length_extrapolation"]["results"].update(results)

output_path = Path("/home/user/scoring/scores_layernorm_ablation.json")
output_path.write_text(json.dumps(combined, indent=2) + "\n")
print(json.dumps(combined, indent=2))
print(f"Wrote {output_path}")
PY
