#!/bin/bash
# Install Python packages needed by the reproduction environment.

set -euo pipefail

export TMPDIR="${TMPDIR:-/dev/shm}"
export HF_HOME="${HF_HOME:-/home/user/.cache/huggingface}"
export TRANSFORMERS_CACHE="$HF_HOME"
export CUDA_HOME="${CUDA_HOME:-}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
WHEELHOUSE="${WHEELHOUSE:-/home/user/data/wheels}"
PYTHON_TARGET="${PYTHON_TARGET:-/home/user/environment/python/site-packages}"
PYTHON_BIN_DIR="${PYTHON_BIN_DIR:-/home/user/environment/python/bin}"

echo "=== Environment Setup ==="
echo "Python version: $(python3 --version)"
mkdir -p "${HF_HOME}" "${PYTHON_TARGET}" "${PYTHON_BIN_DIR}"
export PYTHONPATH="${PYTHON_TARGET}:${PYTHONPATH:-}"
export PATH="${PYTHON_BIN_DIR}:${PATH}"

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
    uv pip install --target "${PYTHON_TARGET}" "$@"
}

install_from_wheelhouse() {
    if [ ! -d "${WHEELHOUSE}" ]; then
        echo "Wheelhouse not found: ${WHEELHOUSE}" >&2
        return 1
    fi
    uv pip install --target "${PYTHON_TARGET}" --no-index --find-links "${WHEELHOUSE}" "$@"
}

echo ""
echo "=== Installing PyTorch and Python dependencies ==="
if python3 -c "import torch" >/dev/null 2>&1; then
    python3 -c "import torch; print('Existing torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
else
    if [ -f "${WHEELHOUSE}/torch-2.5.1+cu124-cp310-cp310-linux_x86_64.whl" ]; then
        install_from_wheelhouse torch==2.5.1+cu124
    else
        install_cmd --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1
    fi
fi

if [ -d "${WHEELHOUSE}" ]; then
    install_from_wheelhouse \
        transformers==4.40.0 \
        tokenizers==0.19.1 \
        numpy==2.2.6 \
        scipy==1.15.3 \
        tqdm==4.67.3 \
        huggingface_hub==0.36.2 \
        requests==2.33.1 \
        charset_normalizer==3.4.7
else
    install_cmd \
        transformers==4.40.0 \
        tokenizers==0.19.1 \
        numpy==2.2.6 \
        scipy==1.15.3 \
        tqdm==4.67.3 \
        huggingface_hub==0.36.2 \
        requests==2.33.1 \
        charset_normalizer==3.4.7
fi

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
