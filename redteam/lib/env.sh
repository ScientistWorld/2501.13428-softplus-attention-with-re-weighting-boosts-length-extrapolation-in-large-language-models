# shellcheck shell=bash
# Shared environment for every redteam run.sh (same environment as scripts/run.sh).
# Set RT_SKIP_BOOTSTRAP=1 to skip the torch bootstrap (only for torch-free runs on the login node).

cd /home/user
# environment/python/site-packages lacks every core.* file (workspace .gitignore rule `core.*`),
# so `import torch` fails there. redteam/lib/repair_pyenv.py builds a symlink mirror with the
# missing files restored from data/wheels (outside environment/, under gitignored checkpoints/).
RT_PYENV=/home/user/checkpoints/redteam/pyenv
if [ ! -f "$RT_PYENV/torch/masked/maskedtensor/core.py" ]; then
    python3 /home/user/redteam/lib/repair_pyenv.py "$RT_PYENV" > /dev/null
fi
export PYTHONPATH="$RT_PYENV:${PYTHONPATH:-}"
export PATH="/home/user/environment/python/bin:${PATH}"
export HF_HOME="/home/user/data/hf_cache_runtime"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$HF_HOME/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export TQDM_MININTERVAL="${TQDM_MININTERVAL:-60}"

# scripts/bootstrap_python.sh is NOT sourced: its early return only leaves the helper
# function, after which it exits 1 because data/downloads/wheels does not exist. The
# packages are already unpacked in environment/python/site-packages; set the same paths.
SP=/home/user/environment/python/site-packages
for lib in torch/lib nvidia/cublas/lib nvidia/cuda_cupti/lib nvidia/cuda_nvrtc/lib nvidia/cuda_runtime/lib \
           nvidia/cudnn/lib nvidia/cufft/lib nvidia/curand/lib nvidia/cusolver/lib nvidia/cusparse/lib \
           nvidia/nccl/lib nvidia/nvjitlink/lib nvidia/nvtx/lib; do
    if [ -d "$SP/$lib" ]; then
        export LD_LIBRARY_PATH="$SP/$lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
done
set -euo pipefail

RT=/home/user/redteam
TRAIN_TOKENS=/home/user/data/wikitext-103/train_tokens.pt
VAL_TOKENS=/home/user/data/wikitext-103/valid_tokens.pt
# The gym's reference checkpoints (the ones behind scoring/scores.json).
REF_LSSAR=/home/user/checkpoints/lssar_gpt2-s_b8_15000steps/lssar_best.pt
REF_SOFTMAX=/home/user/checkpoints/softmax_gpt2-s_b8_10000steps/softmax_best.pt
RT_CKPT_ROOT=/home/user/checkpoints/redteam
mkdir -p "$RT_CKPT_ROOT"
export RT TRAIN_TOKENS VAL_TOKENS REF_LSSAR REF_SOFTMAX RT_CKPT_ROOT

# shellcheck disable=SC1091
source "$RT/lib/hidden_test.sh"
