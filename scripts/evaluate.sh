#!/bin/bash
# Self-contained evaluation entrypoint using only eval/.
#
# Usage:
#   ./scripts/evaluate.sh <checkpoint_path> <model_type> <output_path> [model_size]
#
# The output is written in scoring/reference.json-compatible structure:
# {
#   "experiments": {
#     "length_extrapolation": {"results": {"softmax": {...}}},
#     "passkey_retrieval": {"results": {"softmax": {...}}}
#   }
# }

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

CHECKPOINT="${1:-/home/user/checkpoints/lssar_gpt2-s_b8_15000steps/lssar_best.pt}"
MODEL_TYPE="${2:-lssar}"
OUTPUT="${3:-/home/user/scoring/scores.json}"
MODEL_SIZE="${4:-gpt2-s}"
LSSAR_P="${LSSAR_P:-15.0}"
SEQ_LEN="${SEQ_LEN:-1024}"
VAL_TOKENS="${VAL_TOKENS:-}"

if [ -z "$CHECKPOINT" ]; then
    echo "Usage: $0 <checkpoint_path> <model_type> <output_path>"
    echo "  checkpoint_path: Path to model checkpoint"
    echo "  model_type: 'lssar' or 'softmax'"
    echo "  output_path: Where to write scoring/scores.json (default: /home/user/scoring/scores.json)"
    exit 1
fi

echo "=== Evaluation ==="
echo "  Checkpoint: $CHECKPOINT"
echo "  Model type: $MODEL_TYPE"
echo "  Output: $OUTPUT"

mkdir -p /home/user/scoring

python3 - <<PY
import json
import os
import sys

sys.path.insert(0, "/home/user")
from eval.evaluate_model import evaluate_model

method_name = "lssar_p15" if "${MODEL_TYPE}" == "lssar" else "softmax"
raw = evaluate_model(
    checkpoint_path="${CHECKPOINT}",
    model_type="${MODEL_TYPE}",
    model_size="${MODEL_SIZE}",
    p=float("${LSSAR_P}"),
    seq_len=int("${SEQ_LEN}"),
    val_tokens_path="${VAL_TOKENS}" if "${VAL_TOKENS}" else None,
    device=None,
)
wrapped = {
    "experiments": {
        "length_extrapolation": {
            "results": {
                method_name: raw["length_extrapolation"],
            }
        },
        "passkey_retrieval": {
            "results": {
                method_name: raw["passkey_retrieval"],
            }
        },
    }
}

os.makedirs(os.path.dirname("${OUTPUT}") if os.path.dirname("${OUTPUT}") else ".", exist_ok=True)
with open("${OUTPUT}", "w", encoding="utf-8") as handle:
    json.dump(wrapped, handle, indent=2)

print(f"Results written to ${OUTPUT}")
print(json.dumps(wrapped, indent=2))
PY
