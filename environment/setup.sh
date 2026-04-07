#!/bin/bash
# Install Python packages from pre-downloaded local wheels.
# CRITICAL: Compute nodes have NO INTERNET. All packages must be pre-downloaded.
#
# Wheel directory: /home/user/data/wheels/
# Pre-downloaded wheels cover all needed packages.

set -e

export TMPDIR="${TMPDIR:-/dev/shm}"
export HF_HOME="${HF_HOME:-/home/user/shared/models/hf_cache}"
export TRANSFORMERS_CACHE="$HF_HOME"
export PATH="/root/.local/bin:$PATH"

WHEELS_DIR="/home/user/data/wheels"

echo "=== Environment Setup ==="
echo "Python version: $(python3 --version)"
echo "Wheels directory: $WHEELS_DIR"
ls -la "$WHEELS_DIR/" || echo "Wheels dir not found"

echo "=== Setting up CUDA environment ==="
# GPU drivers are on the host. Find CUDA installation
if [ -d /usr/local/cuda ]; then
    export CUDA_HOME=/usr/local/cuda
elif [ -d /cuda ]; then
    export CUDA_HOME=/cuda
fi
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"
export PATH="${CUDA_HOME}/bin:${PATH}"
echo "CUDA_HOME=$CUDA_HOME"
ls "${CUDA_HOME}/lib64/libcuda.so"* 2>/dev/null || echo "No CUDA libs found"
nvidia-smi 2>&1 | head -5 || echo "nvidia-smi not available"

echo ""
echo "=== Installing wheels ==="
cd "$WHEELS_DIR"

# Install torch first (--no-deps to avoid checking nvidia-* deps, they ship in the wheel)
TORCH_WHL=$(ls torch-*.whl 2>/dev/null | head -1)
if [ -n "$TORCH_WHL" ]; then
    echo "Installing torch from: $TORCH_WHL"
    python3 -m pip install --break-system-packages --no-deps "$TORCH_WHL" 2>&1 | tail -5
fi

# Install remaining packages from local wheels
python3 -m pip install --break-system-packages --no-index --find-links="$WHEELS_DIR" \
    transformers tokenizers numpy scipy tqdm huggingface_hub 2>&1 | tail -10

echo ""
echo "=== Verifying installations ==="
python3 -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>&1
python3 -c "import transformers; print('transformers:', transformers.__version__)" 2>&1
python3 -c "import tokenizers; print('tokenizers:', tokenizers.__version__)" 2>&1
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>&1
python3 -c "import tqdm; print('tqdm:', tqdm.__version__)" 2>&1
echo "=== Setup complete ==="
