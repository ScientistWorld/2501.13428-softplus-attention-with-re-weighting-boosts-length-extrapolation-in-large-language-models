#!/bin/bash
# Populate a workspace-local site-packages tree from predownloaded wheels.

set -euo pipefail

bootstrap_done() {
    if return 0 2>/dev/null; then
        return 0
    fi
    exit 0
}

PYTHON_TARGET="${PYTHON_TARGET:-/home/user/environment/python/site-packages}"
PYTHON_BIN_DIR="${PYTHON_BIN_DIR:-/home/user/environment/python/bin}"
WHEELHOUSE="${WHEELHOUSE:-/home/user/data/downloads/wheels}"
MARKER="${PYTHON_TARGET}/.bootstrap_complete"
export PYTHON_TARGET PYTHON_BIN_DIR WHEELHOUSE MARKER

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
    bootstrap_done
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

python3 - <<'PY'
import os
import shutil
import zipfile
from pathlib import Path

wheelhouse = Path(os.environ["WHEELHOUSE"])
target = Path(os.environ["PYTHON_TARGET"])

shutil.rmtree(target, ignore_errors=True)
target.mkdir(parents=True, exist_ok=True)

wheel_names = [
    "typing_extensions-4.15.0-py3-none-any.whl",
    "filelock-3.25.2-py3-none-any.whl",
    "fsspec-2026.3.0-py3-none-any.whl",
    "jinja2-3.1.6-py3-none-any.whl",
    "markupsafe-3.0.3-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
    "mpmath-1.4.1-py3-none-any.whl",
    "networkx-3.4.2-py3-none-any.whl",
    "sympy-1.14.0-py3-none-any.whl",
    "numpy-2.2.6-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "scipy-1.15.3-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "tqdm-4.67.3-py3-none-any.whl",
    "certifi-2026.2.25-py3-none-any.whl",
    "charset_normalizer-3.4.7-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
    "idna-3.11-py3-none-any.whl",
    "urllib3-2.6.3-py3-none-any.whl",
    "requests-2.33.1-py3-none-any.whl",
    "packaging-26.0-py3-none-any.whl",
    "pyyaml-6.0.3-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
    "regex-2026.4.4-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
    "safetensors-0.7.0-cp38-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "hf_xet-1.4.3-cp37-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
    "huggingface_hub-0.36.2-py3-none-any.whl",
    "tokenizers-0.19.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "transformers-4.40.0-py3-none-any.whl",
    "nvidia_cublas_cu12-12.4.5.8-py3-none-manylinux2014_x86_64.whl",
    "nvidia_cuda_cupti_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl",
    "nvidia_cuda_nvrtc_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl",
    "nvidia_cuda_runtime_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl",
    "nvidia_cudnn_cu12-9.1.0.70-py3-none-manylinux2014_x86_64.whl",
    "nvidia_cufft_cu12-11.2.1.3-py3-none-manylinux2014_x86_64.whl",
    "nvidia_curand_cu12-10.3.5.147-py3-none-manylinux2014_x86_64.whl",
    "nvidia_cusolver_cu12-11.6.1.9-py3-none-manylinux2014_x86_64.whl",
    "nvidia_cusparse_cu12-12.3.1.170-py3-none-manylinux2014_x86_64.whl",
    "nvidia_nccl_cu12-2.21.5-py3-none-manylinux2014_x86_64.whl",
    "nvidia_nvjitlink_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl",
    "nvidia_nvtx_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl",
    "torch-2.5.1+cu124-cp310-cp310-linux_x86_64.whl",
]

missing = [name for name in wheel_names if not (wheelhouse / name).exists()]
if missing:
    raise SystemExit(f"Missing required wheels: {missing}")

for path in target.glob("*.dist-info"):
    shutil.rmtree(path, ignore_errors=True)

for wheel_name in wheel_names:
    wheel_path = wheelhouse / wheel_name
    print(f"Extracting {wheel_path.name}")
    with zipfile.ZipFile(wheel_path) as zf:
        zf.extractall(target)

# Torch ships both the compiled extension `torch/_C*.so` and a stub-only
# `torch/_C/` package. Raw extraction leaves that stub package ahead of the
# extension import path, so remove it explicitly.
shutil.rmtree(target / "torch" / "_C", ignore_errors=True)
PY

touch "${MARKER}"

append_cuda_lib_paths

python3 - <<'PY'
import torch, transformers, tokenizers, numpy, scipy, tqdm, huggingface_hub
print("bootstrap torch:", torch.__version__)
print("bootstrap transformers:", transformers.__version__)
PY
