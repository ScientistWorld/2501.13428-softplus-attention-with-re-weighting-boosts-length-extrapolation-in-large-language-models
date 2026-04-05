#!/bin/bash
# Install Python packages into the container overlay.
# Only pip installs here — NOT in container.def.
# Use TMPDIR=/dev/shm to avoid overlay space issues.

set -e

# Use uv for fast installation with /dev/shm for temp files
export TMPDIR="${TMPDIR:-/dev/shm}"

uv pip install --system \
    torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
    transformers \
    tokenizers \
    huggingface_hub \
    datasets \
    accelerate \
    lm-eval \
    numpy \
    scipy \
    tqdm
