#!/bin/bash
# Populate a workspace-local site-packages tree from predownloaded wheels.

set -euo pipefail

PYTHON_TARGET="${PYTHON_TARGET:-/home/user/environment/python/site-packages}"
PYTHON_BIN_DIR="${PYTHON_BIN_DIR:-/home/user/environment/python/bin}"
WHEELHOUSE="${WHEELHOUSE:-/home/user/data/wheels}"
MARKER="${PYTHON_TARGET}/.bootstrap_complete"

mkdir -p "${PYTHON_TARGET}" "${PYTHON_BIN_DIR}"
export PYTHONPATH="${PYTHON_TARGET}:${PYTHONPATH:-}"
export PATH="${PYTHON_BIN_DIR}:${PATH}"

append_cuda_lib_paths() {
    local libdirs=""
    local base
    for base in \
        "${PYTHON_TARGET}/torch/lib" \
        "${PYTHON_TARGET}/nvidia/cublas/lib" \
        "${PYTHON_TARGET}/nvidia/cuda_cupti/lib" \
        "${PYTHON_TARGET}/nvidia/cuda_nvrtc/lib" \
        "${PYTHON_TARGET}/nvidia/cuda_runtime/lib" \
        "${PYTHON_TARGET}/nvidia/cudnn/lib" \
        "${PYTHON_TARGET}/nvidia/cufft/lib" \
        "${PYTHON_TARGET}/nvidia/curand/lib" \
        "${PYTHON_TARGET}/nvidia/cusolver/lib" \
        "${PYTHON_TARGET}/nvidia/cusparse/lib" \
        "${PYTHON_TARGET}/nvidia/nccl/lib" \
        "${PYTHON_TARGET}/nvidia/nvjitlink/lib" \
        "${PYTHON_TARGET}/nvidia/nvtx/lib"
    do
        if [ -d "${base}" ]; then
            if [ -z "${libdirs}" ]; then
                libdirs="${base}"
            else
                libdirs="${libdirs}:${base}"
            fi
        fi
    done
    export LD_LIBRARY_PATH="${libdirs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
}

append_cuda_lib_paths

if python3 - <<'PY' >/dev/null 2>&1
import torch, transformers, tokenizers, numpy, scipy, tqdm, huggingface_hub
PY
then
    exit 0
fi

if [ ! -d "${WHEELHOUSE}" ]; then
    echo "Wheelhouse missing: ${WHEELHOUSE}" >&2
    exit 1
fi

if [ ! -f "${WHEELHOUSE}/torch-2.5.1+cu124-cp310-cp310-linux_x86_64.whl" ]; then
    echo "Required torch wheel missing from ${WHEELHOUSE}" >&2
    exit 1
fi

echo "Bootstrapping Python packages from ${WHEELHOUSE}"

rm -rf "${PYTHON_TARGET}"
mkdir -p "${PYTHON_TARGET}"
mkdir -p /home/user/tmp/pip
export TMPDIR="${TMPDIR:-/home/user/tmp/pip}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/home/user/tmp/pip-cache}"
mkdir -p "${PIP_CACHE_DIR}"

if python3 -m pip --version >/dev/null 2>&1; then
    PIP_INSTALL=(python3 -m pip install)
else
    if python3 -m ensurepip --upgrade >/dev/null 2>&1; then
        PIP_INSTALL=(python3 -m pip install)
    elif command -v uv >/dev/null 2>&1; then
        PIP_INSTALL=(uv pip install)
    else
        echo "Neither pip nor uv is available for offline bootstrap." >&2
        exit 1
    fi
fi

"${PIP_INSTALL[@]}" --no-index --find-links "${WHEELHOUSE}" --target "${PYTHON_TARGET}" --upgrade --no-deps \
    typing_extensions==4.15.0 \
    filelock==3.25.2 \
    fsspec==2026.3.0 \
    jinja2==3.1.6 \
    markupsafe==3.0.3 \
    mpmath==1.4.1 \
    networkx==3.4.2 \
    sympy==1.14.0 \
    numpy==2.2.6 \
    scipy==1.15.3 \
    tqdm==4.67.3 \
    certifi==2026.2.25 \
    charset_normalizer==3.4.7 \
    idna==3.11 \
    urllib3==2.6.3 \
    requests==2.33.1 \
    packaging==26.0 \
    pyyaml==6.0.3 \
    regex==2026.4.4 \
    safetensors==0.7.0 \
    hf_xet==1.4.3 \
    huggingface_hub==0.36.2 \
    tokenizers==0.19.1 \
    transformers==4.40.0 \
    nvidia-cublas-cu12==12.4.5.8 \
    nvidia-cuda-cupti-cu12==12.4.127 \
    nvidia-cuda-nvrtc-cu12==12.4.127 \
    nvidia-cuda-runtime-cu12==12.4.127 \
    nvidia-cudnn-cu12==9.1.0.70 \
    nvidia-cufft-cu12==11.2.1.3 \
    nvidia-curand-cu12==10.3.5.147 \
    nvidia-cusolver-cu12==11.6.1.9 \
    nvidia-cusparse-cu12==12.3.1.170 \
    nvidia-nccl-cu12==2.21.5 \
    nvidia-nvjitlink-cu12==12.4.127 \
    nvidia-nvtx-cu12==12.4.127 \
    torch==2.5.1+cu124

touch "${MARKER}"

append_cuda_lib_paths

python3 - <<'PY'
import torch, transformers, tokenizers, numpy, scipy, tqdm, huggingface_hub
print("bootstrap torch:", torch.__version__)
print("bootstrap transformers:", transformers.__version__)
PY
