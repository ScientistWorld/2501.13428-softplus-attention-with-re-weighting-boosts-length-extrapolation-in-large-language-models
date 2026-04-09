#!/bin/bash
# Install Python packages needed by the reproduction environment.

set -euo pipefail

export TMPDIR="${TMPDIR:-/dev/shm}"
export HF_HOME="${HF_HOME:-/home/user/.cache/huggingface}"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTHONUSERBASE="${PYTHONUSERBASE:-/home/user/.local}"
export PATH="${PYTHONUSERBASE}/bin:$PATH"
export PY_SITE_PACKAGES="${PY_SITE_PACKAGES:-${PYTHONUSERBASE}/lib/python3.10/site-packages}"
export PYTHONPATH="${PY_SITE_PACKAGES}:${PYTHONPATH:-}"
export CUDA_HOME="${CUDA_HOME:-}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"

ensure_target_dir() {
    mkdir -p "${PY_SITE_PACKAGES}"
    mkdir -p "${HF_HOME}"
}

echo "=== Environment Setup ==="
echo "Python version: $(python3 --version)"
ensure_target_dir

echo "=== Setting up CUDA environment ==="
if [ -d /usr/local/cuda ]; then
    export CUDA_HOME=/usr/local/cuda
elif [ -d /cuda ]; then
    export CUDA_HOME=/cuda
fi
if [ -n "${CUDA_HOME}" ]; then
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"
    export PATH="${CUDA_HOME}/bin:${PATH}"
fi
echo "CUDA_HOME=${CUDA_HOME:-not-found}"
if [ -n "${CUDA_HOME}" ]; then
    ls "${CUDA_HOME}/lib64/libcuda.so"* 2>/dev/null || echo "No CUDA libs found"
fi
nvidia-smi 2>&1 | head -5 || echo "nvidia-smi not available"

install_cmd() {
    python3 -m pip install --target "${PY_SITE_PACKAGES}" "$@"
}

echo ""
echo "=== Installing PyTorch ==="
if python3 -c "import torch" >/dev/null 2>&1; then
    python3 -c "import torch; print('Existing torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
else
    install_cmd --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
fi

echo ""
echo "=== Installing Python dependencies ==="
install_cmd \
    transformers==4.40.0 \
    tokenizers==0.19.1 \
    numpy \
    scipy \
    tqdm \
    huggingface_hub \
    requests \
    charset_normalizer

echo ""
echo "=== Verifying installations ==="
python3 -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>&1
python3 -c "import transformers; print('transformers:', transformers.__version__)" 2>&1
python3 -c "import tokenizers; print('tokenizers:', tokenizers.__version__)" 2>&1
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>&1
python3 -c "import scipy; print('scipy:', scipy.__version__)" 2>&1
python3 -c "import tqdm; print('tqdm:', tqdm.__version__)" 2>&1
python3 -c "import huggingface_hub; print('huggingface_hub:', huggingface_hub.__version__)" 2>&1
echo "=== Setup complete ==="
