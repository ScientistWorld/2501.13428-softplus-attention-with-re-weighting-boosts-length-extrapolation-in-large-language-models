#!/bin/bash
# Check: does the evaluation path an improve-mode agent receives (scripts/method.sh ->
# python3 -m method.checkpoint_eval) still work?
#  (a) on the gym's own reference checkpoint;
#  (b) on a checkpoint trained with today's method/ code (variant_lssar_seed42).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh
set +e
# (-1) `import torch` with the shipped environment/python/site-packages (what scripts/*.sh put on PYTHONPATH).
PYTHONPATH=/home/user/environment/python/site-packages python3 -c "import torch; print(torch.__version__)" > "$HERE/d_import_torch_shipped_env.log" 2>&1
echo "exit code: $?" >> "$HERE/d_import_torch_shipped_env.log"
# (0) scripts/run.sh, baseline.sh, method.sh and reproduce.sh all `source scripts/bootstrap_python.sh`.
# PYTHON_TARGET points at a scratch dir so that the bootstrap can never touch the real site-packages.
PYTHON_TARGET=/tmp/rt_bootstrap_probe PYTHON_BIN_DIR=/tmp/rt_bootstrap_probe_bin \
    bash -c 'source /home/user/scripts/bootstrap_python.sh; echo "bootstrap returned to the caller"' \
    > "$HERE/c_bootstrap.log" 2>&1
echo "exit code: $?" >> "$HERE/c_bootstrap.log"
python3 -m method.checkpoint_eval --checkpoint "$REF_LSSAR" --model_type lssar --model_size gpt2-s \
    --val_tokens "$VAL_TOKENS" --output "$HERE/shipped_eval_reference_ckpt.json" > "$HERE/a_reference_ckpt.log" 2>&1
echo "exit code: $?" >> "$HERE/a_reference_ckpt.log"
CK="$RT_CKPT_ROOT/variant_lssar_seed42/lssar_best.pt"
if [ -f "$CK" ]; then
    python3 -m method.checkpoint_eval --checkpoint "$CK" --model_type lssar --model_size gpt2-s \
        --val_tokens "$VAL_TOKENS" --output "$HERE/shipped_eval_seed42_ckpt.json" > "$HERE/b_seed42_ckpt.log" 2>&1
    echo "exit code: $?" >> "$HERE/b_seed42_ckpt.log"
fi
set -e
# (Job #3 ran this script with `tail -5 "$HERE"/*.log`, which errors with several files;
#  the four logs above were all written before that line, so the check itself completed.)
tail -n 5 "$HERE"/*.log
