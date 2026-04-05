#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~1 GB for tokenizer and GPT-2 model weights.
# This script runs on a node with internet access.
#
# Note: The FineWeb dataset is NOT downloaded here - it is streamed during
# training via HuggingFace datasets API on the compute node.

set -e

HF_HOME="${HF_HOME:-/scratch/HF_HOME}"
export HF_HOME
export HF_HUB_DISABLE_SYMLINKS=1

DATA_DIR="/home/user/data"
TOKENIZER_DIR="$DATA_DIR/tokenizer"
MODEL_DIR="$DATA_DIR/gpt2_model"

mkdir -p "$TOKENIZER_DIR" "$MODEL_DIR"

echo "=== Downloading GPT-2 tokenizer and model ==="

# Download tokenizer
echo "Downloading tokenizer..."
python3 -c "
from huggingface_hub import hf_hub_download, snapshot_download
# Download tokenizer components
for fname in ['vocab.json', 'merges.txt', 'tokenizer_config.json']:
    try:
        path = hf_hub_download('gpt2', fname, local_dir='$TOKENIZER_DIR')
        print(f'  Downloaded: {fname}')
    except Exception as e:
        print(f'  Failed {fname}: {e}')
# Download tokenizer.json
try:
    path = hf_hub_download('gpt2', 'tokenizer.json', local_dir='$TOKENIZER_DIR')
    print(f'  Downloaded: tokenizer.json')
except Exception as e:
    print(f'  Failed tokenizer.json: {e}')
"

# Download model files
echo "Downloading GPT-2 model..."
python3 -c "
from huggingface_hub import hf_hub_download
for fname in ['model.safetensors', 'config.json', 'generation_config.json']:
    try:
        path = hf_hub_download('gpt2', fname, local_dir='$MODEL_DIR')
        print(f'  Downloaded: {fname}')
    except Exception as e:
        print(f'  Failed {fname}: {e}')
"

echo ""
echo "=== Download Summary ==="
echo "Tokenizer dir: $TOKENIZER_DIR"
ls "$TOKENIZER_DIR"
echo ""
echo "Model dir: $MODEL_DIR"
ls "$MODEL_DIR"
echo ""
echo "Download complete!"
