#!/bin/bash
# Faithful-architecture ablation run:
# train matched Softmax, LSSA, and LSSAR GPT-2-s models with RoPE and
# standard GPT-2-style LayerNorm/biases, then score their length losses.

set -euo pipefail

cd /home/user

mkdir -p /home/user/logs /home/user/scoring

export MODEL_SIZE="gpt2-s"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
export MAX_STEPS="${MAX_STEPS:-600}"
export TRAIN_TOKENS="${TRAIN_TOKENS:-/home/user/data/downloads/wikitext-103/tokenized/train_tokens.pt}"
export VAL_TOKENS="${VAL_TOKENS:-/home/user/data/downloads/wikitext-103/tokenized/valid_tokens.pt}"

export CHECKPOINT_DIR="/home/user/checkpoints/softmax_gpt2-s_layernorm_steps${MAX_STEPS}"
bash /home/user/scripts/baseline.sh 2>&1 | tee /home/user/logs/softmax_layernorm_ablation.log

export MODEL_TYPE="lssa"
export P="15.0"
export CHECKPOINT_DIR="/home/user/checkpoints/lssa_gpt2-s_layernorm_steps${MAX_STEPS}"
bash /home/user/scripts/method.sh 2>&1 | tee /home/user/logs/lssa_layernorm_ablation.log

export MODEL_TYPE="lssar"
export P="15.0"
export CHECKPOINT_DIR="/home/user/checkpoints/lssar_gpt2-s_layernorm_steps${MAX_STEPS}"
bash /home/user/scripts/method.sh 2>&1 | tee /home/user/logs/lssar_layernorm_ablation.log

python3 - <<'PY'
import json
from pathlib import Path

paths = {
    "softmax": Path("/home/user/scoring/scores_softmax.json"),
    "lssa": Path("/home/user/scoring/scores_lssa.json"),
    "lssar_p15": Path("/home/user/scoring/scores_lssar.json"),
}

merged = {"experiments": {"length_extrapolation": {"results": {}}}}
for method_name, path in paths.items():
    data = json.loads(path.read_text())
    metrics = data.get("experiments", {}).get("length_extrapolation", {}).get("results", {}).get(method_name)
    if metrics is None:
        raise KeyError(f"Missing length_extrapolation result for {method_name} in {path}")
    merged["experiments"]["length_extrapolation"]["results"][method_name] = metrics

out = Path("/home/user/scoring/scores_layernorm_ablation.json")
out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
print(json.dumps(merged, indent=2))
PY
