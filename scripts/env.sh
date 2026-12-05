# shellcheck shell=bash
# Source this file: makes `python3` able to import torch + tokenizers inside the job container.
#
# 1. Normal path: packages installed system-wide by environment/setup.sh.
# 2. Fallback (this workspace's legacy layout): environment/python/site-packages unpacked
#    from data/wheels; scripts/repair_pyenv.py restores the files the old `core.*`
#    .gitignore rule dropped, into a gitignored mirror.
cd /home/user
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

if ! python3 -c "import torch, tokenizers" >/dev/null 2>&1; then
    GYM_PYENV=/home/user/environment/python/repaired-site-packages
    if [ ! -f "$GYM_PYENV/torch/masked/maskedtensor/core.py" ] && [ -d /home/user/environment/python/site-packages/torch ]; then
        python3 /home/user/scripts/repair_pyenv.py "$GYM_PYENV" > /tmp/repair_pyenv.log 2>&1 || true
    fi
    if [ -d "$GYM_PYENV/torch" ]; then
        export PYTHONPATH="$GYM_PYENV${PYTHONPATH:+:${PYTHONPATH}}"
        for lib in torch/lib nvidia/cublas/lib nvidia/cuda_cupti/lib nvidia/cuda_nvrtc/lib nvidia/cuda_runtime/lib \
                   nvidia/cudnn/lib nvidia/cufft/lib nvidia/curand/lib nvidia/cusolver/lib nvidia/cusparse/lib \
                   nvidia/nccl/lib nvidia/nvjitlink/lib nvidia/nvtx/lib; do
            [ -d "$GYM_PYENV/$lib" ] && export LD_LIBRARY_PATH="$GYM_PYENV/$lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        done
    fi
fi
python3 -c "import torch, tokenizers" >/dev/null 2>&1 || { echo "[env.sh] torch/tokenizers not importable" >&2; }
