#!/bin/bash
# Install Python packages into the container overlay.
# Uses pre-downloaded wheels from /home/user/data/wheels for fast installation.
# Only pip installs here — NOT in container.def.

set -e

export TMPDIR="${TMPDIR:-/dev/shm}"
export HF_HOME="${HF_HOME:-/home/user/shared/models/hf_cache}"

WHEELS_DIR="/home/user/data/wheels"

# Install torch from local wheel (CUDA-enabled, pre-downloaded)
if [ -d "$WHEELS_DIR" ]; then
    TORCH_WHL=$(ls "$WHEELS_DIR"/torch-*.whl 2>/dev/null | head -1)
    if [ -n "$TORCH_WHL" ] && [ -f "$TORCH_WHL" ]; then
        echo "Installing torch from local wheel: $TORCH_WHL"
        pip install --no-deps "$TORCH_WHL"
    else
        echo "Torch wheel not found locally, downloading..."
        pip install torch --index-url https://download.pytorch.org/whl/cu124
    fi
else
    echo "Wheels directory not found, downloading torch..."
    pip install torch --index-url https://download.pytorch.org/whl/cu124
fi

# Install other packages - prefer local wheels, fall back to PyPI
if [ -d "$WHEELS_DIR" ] && [ "$(ls -A $WHEELS_DIR/*.whl 2>/dev/null | wc -l)" -gt 1 ]; then
    echo "Installing packages from local wheels..."
    pip install --find-links="$WHEELS_DIR" \
        transformers tokenizers huggingface_hub datasets accelerate numpy scipy tqdm
else
    echo "Installing packages from PyPI..."
    pip install transformers tokenizers huggingface_hub datasets accelerate numpy scipy tqdm
fi
