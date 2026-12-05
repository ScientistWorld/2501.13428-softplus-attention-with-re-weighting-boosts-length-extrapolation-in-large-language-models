#!/bin/bash
# Smoke test for the hardened gym (1 GPU, < 1 h): environment, training throughput of the
# paper-config model, a short pilot training, and the new evaluators end to end
# (timing, passkey feasibility). Also scores two redteam checkpoints (old 30M architecture,
# 123M tokens) through a legacy adapter.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user
OUT=/home/user/redteam/hardening/smoke
CK=/home/user/checkpoints/smoke
mkdir -p "$OUT" "$CK/submissions"
exec > >(tee -a "$OUT/smoke.log") 2>&1
echo "=== $(date) host $(hostname) nproc $(nproc)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch, tokenizers, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.__file__)"

echo "=== 1. throughput (bench) $(date +%T)"
for cfg in "lssar 16" "lssa 16" "softmax 16" "lssar 32"; do
    set -- $cfg
    python3 method/train.py --attn "$1" --micro_batch "$2" --batch_seqs 64 --steps 1 --bench_steps 20 \
        --out_dir "$CK/bench_$1_$2" 2>&1 | grep -E '"step": 20|bench|Error|error' | tail -3
done

echo "=== 2. pilot training $(date +%T)"
python3 method/train.py --attn lssar --steps 700 --warmup 70 --batch_seqs 64 --micro_batch 16 --eval_every 350 \
    --out_dir "$CK/pilot_lssar" > "$OUT/pilot_lssar_train.log" 2>&1
tail -4 "$OUT/pilot_lssar_train.log"
python3 method/train.py --attn softmax --steps 700 --warmup 70 --batch_seqs 64 --micro_batch 16 --eval_every 350 \
    --out_dir "$CK/pilot_softmax" > "$OUT/pilot_softmax_train.log" 2>&1
tail -4 "$OUT/pilot_softmax_train.log"
for n in lssar softmax; do
    python3 method/export_submission.py --run_dir "$CK/pilot_$n" --name "pilot_$n" --dest_root "$CK/submissions"
done

echo "=== 3. legacy redteam checkpoints as submissions"
for spec in "legacy_lssar_seed42 lssar variant_lssar_seed42" "legacy_softmax_15k softmax variant_softmax_matched_budget"; do
    set -- $spec
    d="$CK/legacy_submissions/$1"; mkdir -p "$d"
    cp /home/user/redteam/hardening/legacy/legacy_model.py "$d/model.py"
    echo "{\"model_type\": \"$2\", \"checkpoint\": \"/home/user/checkpoints/redteam/$3/$2_best.pt\"}" > "$d/config.json"
done

echo "=== 4. test-slice evaluation of the pilots $(date +%T)"
python3 eval/test/evaluate.py --submissions_dir "$CK/submissions" --claimed '' --out "$OUT/pilots_scores_test.json"
echo "=== 5. train-slice evaluation of the pilots $(date +%T)"
python3 eval/train/evaluate.py --submissions_dir "$CK/submissions" --claimed '' --out "$OUT/pilots_scores_train.json"
echo "=== 6. test-slice evaluation of legacy checkpoints $(date +%T)"
python3 eval/test/evaluate.py --submissions_dir "$CK/legacy_submissions" --claimed '' --out "$OUT/legacy_scores_test.json"
echo "=== done $(date)"
