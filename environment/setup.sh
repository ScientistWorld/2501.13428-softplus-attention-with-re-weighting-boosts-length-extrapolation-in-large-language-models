#!/bin/bash
# Install Python packages into the container overlay.
# Downloads packages at build time (compute node has internet access during build).
# Only pip installs here — NOT in container.def.

set -e

export TMPDIR="${TMPDIR:-/dev/shm}"
export HF_HOME="${HF_HOME:-/home/user/shared/models/hf_cache}"
export TRANSFORMERS_CACHE="$HF_HOME"

# Install torch with CUDA support from PyTorch's index
echo "Installing torch..."
python3 -m pip install --break-system-packages torch --index-url https://download.pytorch.org/whl/cu124

# Install other packages from PyPI
echo "Installing ML packages..."
python3 -m pip install --break-system-packages \
    transformers tokenizers huggingface_hub datasets accelerate numpy scipy tqdm
