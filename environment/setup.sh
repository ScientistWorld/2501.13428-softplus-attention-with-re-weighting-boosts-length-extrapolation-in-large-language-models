#!/bin/bash
# Python packages for the gym container (runs at container build time, with internet).
# OS-level packages are in container.def. Compute nodes have no internet, so everything
# the method, the evaluators and the hidden test import is installed here.
set -euo pipefail

echo "=== Environment Setup ==="
python3 --version

# PyTorch 2.5.1 with CUDA 12.4 runtime (pulls nvidia-* runtime wheels and triton).
uv pip install --system --index-url https://download.pytorch.org/whl/cu124 "torch==2.5.1"
# Tokenizer (passkey prompts in eval/), progress bars, parquet reader for scripts/download.sh.
uv pip install --system "numpy<2.3" "tokenizers==0.19.1" "tqdm" "pyarrow"

python3 - <<'PY'
import torch, tokenizers
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("tokenizers", tokenizers.__version__)
PY
echo "=== Setup complete ==="
