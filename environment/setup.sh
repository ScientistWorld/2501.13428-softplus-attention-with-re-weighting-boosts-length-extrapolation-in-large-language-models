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
ls -la "$WHEELS_DIR/"

echo ""
echo "=== Installing wheels ==="
cd "$WHEELS_DIR"

# Install torch first (needs extra index for nvidia-* deps, use --find-links as fallback)
# Use --no-deps first to install torch without checking nvidia-* deps (they're in the wheel)
python3 -m pip install --break-system-packages --no-deps --find-links="$WHEELS_DIR" torch*.whl 2>&1 | tail -5

# Install remaining packages (these don't have problematic deps)
python3 -m pip install --break-system-packages --no-index --find-links="$WHEELS_DIR" *.whl 2>&1 | tail -10

echo ""
echo "=== Verifying installations ==="
python3 -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>&1
python3 -c "import transformers; print('transformers:', transformers.__version__)" 2>&1
python3 -c "import tokenizers; print('tokenizers:', tokenizers.__version__)" 2>&1
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>&1
python3 -c "import tqdm; print('tqdm:', tqdm.__version__)" 2>&1
echo "=== Setup complete ==="
