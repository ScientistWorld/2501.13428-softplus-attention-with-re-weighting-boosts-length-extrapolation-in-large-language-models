#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (data/ and environment/python bound read-only).
source /home/user/scripts/env.sh
# copy 1: stored submissions (LSSAR reference, softmax baseline) through the hidden test, 1K to 128K
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: frozen-weight local/global hybrids of the reference (HARDENING.md's wrapper code, redteam/review/review_wrap.sh):
# 25% global (HARDENING.md's better variant) and 50% global (the review probe)
source redteam/review/review_wrap.sh; mkdir -p vsubs; wrap variant_local_global 0.25; wrap vprobe_local_global_f50 0.5
cp -r checkpoints/submissions/lssar_p15 vsubs/lssar_p15
python3 eval/test/evaluate.py --submissions_dir /home/user/vsubs --claimed '' --out redteam/review/vvariants_test.json
# copy 2 (no checkpoints): reference and softmax baseline trained from scratch (seed 0), then both evaluators
SEED=0 bash scripts/reproduce.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
