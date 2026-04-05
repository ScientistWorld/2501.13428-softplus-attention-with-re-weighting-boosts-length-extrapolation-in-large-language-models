#!/bin/bash
# Install Python packages into the container overlay.
# Uses pre-downloaded wheels from /home/user/data/wheels for fast installation.
# Only pip installs here — NOT in container.def.

set -e

export TMPDIR="${TMPDIR:-/dev/shm}"
export HF_HOME="${HF_HOME:-/home/user/shared/models/hf_cache}"
export TRANSFORMERS_CACHE="$HF_HOME"

WHEELS_DIR="/home/user/data/wheels"

# Install torch from local wheel (CUDA-enabled, pre-downloaded for Python 3.12)
if [ -d "$WHEELS_DIR" ]; then
    TORCH_WHL=$(ls "$WHEELS_DIR"/torch-*.whl 2>/dev/null | head -1)
    if [ -n "$TORCH_WHL" ] && [ -f "$TORCH_WHL" ]; then
        echo "Installing torch from local wheel: $TORCH_WHL"
        python3 -m pip install --no-deps --break-system-packages "$TORCH_WHL"
    else
        echo "Torch wheel not found locally, downloading..."
        python3 -m pip install --break-system-packages torch --index-url https://download.pytorch.org/whl/cu124
    fi
else
    echo "Wheels directory not found, downloading torch..."
    python3 -m pip install --break-system-packages torch --index-url https://download.pytorch.org/whl/cu124
fi

# Install other packages - prefer local wheels, fall back to PyPI
if [ -d "$WHEELS_DIR" ] && [ "$(ls -A $WHEELS_DIR/*.whl 2>/dev/null | wc -l)" -gt 1 ]; then
    echo "Installing packages from local wheels..."
    python3 -m pip install --break-system-packages \
        --find-links="$WHEELS_DIR" \
        transformers tokenizers huggingface_hub datasets accelerate numpy scipy tqdm
else
    echo "Installing packages from PyPI..."
    python3 -m pip install --break-system-packages \
        transformers tokenizers huggingface_hub datasets accelerate numpy scipy tqdm
fi
