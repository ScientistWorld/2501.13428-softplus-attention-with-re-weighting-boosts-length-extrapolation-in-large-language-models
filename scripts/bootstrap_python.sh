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

python3 - <<'PY'
from pathlib import Path
import zipfile

wheelhouse = Path("/home/user/data/wheels")
target = Path("/home/user/environment/python/site-packages")
target.mkdir(parents=True, exist_ok=True)

wheels = [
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
    "torch-2.5.1+cu124-cp310-cp310-linux_x86_64.whl",
]

missing = [name for name in wheels if not (wheelhouse / name).exists()]
if missing:
    raise FileNotFoundError(f"Missing wheels: {missing}")

for wheel_name in wheels:
    with zipfile.ZipFile(wheelhouse / wheel_name) as zf:
        zf.extractall(target)
PY

touch "${MARKER}"

python3 - <<'PY'
import torch, transformers, tokenizers, numpy, scipy, tqdm, huggingface_hub
print("bootstrap torch:", torch.__version__)
print("bootstrap transformers:", transformers.__version__)
PY
