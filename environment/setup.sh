#!/bin/bash
# Verify local Python artifacts needed by the reproduction environment.

set -euo pipefail

export TMPDIR="${TMPDIR:-/dev/shm}"
export HF_HOME="${HF_HOME:-/home/user/.cache/huggingface}"
export TRANSFORMERS_CACHE="$HF_HOME"
export CUDA_HOME="${CUDA_HOME:-}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
WHEELHOUSE="${WHEELHOUSE:-/home/user/data/wheels}"

echo "=== Environment Setup ==="
echo "Python version: $(python3 --version)"
mkdir -p "${HF_HOME}"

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

echo ""
echo "=== Verifying offline Python wheelhouse ==="
if [ ! -d "${WHEELHOUSE}" ]; then
    echo "Wheelhouse not available during setup: ${WHEELHOUSE}"
    echo "Runtime bootstrap will use the workspace-mounted wheelhouse instead."
    echo "=== Setup complete ==="
    exit 0
fi

required_wheels=(
    "torch-2.5.1+cu124-cp310-cp310-linux_x86_64.whl"
    "transformers-4.40.0-py3-none-any.whl"
    "tokenizers-0.19.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    "numpy-2.2.6-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    "scipy-1.15.3-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    "tqdm-4.67.3-py3-none-any.whl"
    "huggingface_hub-0.36.2-py3-none-any.whl"
    "requests-2.33.1-py3-none-any.whl"
    "charset_normalizer-3.4.7-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl"
)

for wheel in "${required_wheels[@]}"; do
    if [ ! -f "${WHEELHOUSE}/${wheel}" ]; then
        echo "Missing wheel: ${WHEELHOUSE}/${wheel}" >&2
        exit 1
    fi
done

echo ""
echo "=== Verified wheelhouse contents ==="
printf 'wheelhouse: %s\n' "${WHEELHOUSE}"
echo "=== Setup complete ==="
