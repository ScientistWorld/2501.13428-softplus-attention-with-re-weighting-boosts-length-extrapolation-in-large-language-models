#!/bin/bash
# Install Python packages into the container overlay.
# Only pip installs here — NOT in container.def.

set -e

# Use uv for fast installation (already available in container)
uv pip install --system \
    torch==2.5.1 \
    torchvision==0.20.1 \
    torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
    transformers==4.46.3 \
    tokenizers==0.20.3 \
    huggingface_hub==0.27.1 \
    datasets==3.2.0 \
    accelerate==1.2.1 \
    lm-eval==0.4.5 \
    numpy==1.26.4 \
    scipy==1.14.1 \
    tqdm==4.67.1
