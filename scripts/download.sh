#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~500MB for tokenizer and GPT-2 model weights.
# This script runs on a node with internet access.
#
# Note: Training data is generated synthetically via generate_synthetic_data.py.
# FineWeb dataset is NOT used since HF hub cache is unavailable on compute nodes.

set -e

# Use local storage to avoid GPFS space issues
export HF_HOME="/home/user/data/hf_cache"
mkdir -p "$HF_HOME"

DATA_DIR="/home/user/data"
TOKENIZER_DIR="$DATA_DIR/tokenizer"
MODEL_DIR="$DATA_DIR/gpt2_model"

mkdir -p "$TOKENIZER_DIR" "$MODEL_DIR"

echo "=== Downloading GPT-2 tokenizer and model ==="

# Download tokenizer
echo "Downloading tokenizer..."
for fname in vocab.json merges.txt tokenizer_config.json tokenizer.json; do
    if [ ! -f "$TOKENIZER_DIR/$fname" ]; then
        python3 -c "
from huggingface_hub import hf_hub_download
path = hf_hub_download('gpt2', '$fname', local_dir='$TOKENIZER_DIR')
print(f'  Downloaded: $fname')
" || echo "  Failed: $fname"
    else
        echo "  Already exists: $fname"
    fi
done

# Download model files
echo "Downloading GPT-2 model..."
for fname in model.safetensors config.json generation_config.json; do
    if [ ! -f "$MODEL_DIR/$fname" ]; then
        python3 -c "
from huggingface_hub import hf_hub_download
path = hf_hub_download('gpt2', '$fname', local_dir='$MODEL_DIR')
print(f'  Downloaded: $fname')
" || echo "  Failed: $fname"
    else
        echo "  Already exists: $fname"
    fi
done

echo ""
echo "=== Download Summary ==="
echo "Tokenizer dir: $TOKENIZER_DIR"
ls "$TOKENIZER_DIR"
echo ""
echo "Model dir: $MODEL_DIR"
ls "$MODEL_DIR"
echo ""
echo "Download complete!"
