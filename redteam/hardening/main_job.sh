#!/bin/bash
# Hardening main job (2 GPUs). Resumable: every finished task leaves status/<task>.done.
#
# Lane A (cuda:0): the reference run alone on its GPU, then a second seed, a short run,
#                  their test-slice scores and the failure probes.
# Lane B (cuda:1): matched-budget Softmax baseline, LSSA ablation, out-of-bounds 8K
#                  fine-tune, +50% training (continued from the reference), train-on-
#                  validation, sliding-window and copy-cache shortcuts, forged-score files.
# Final:           scripts/reproduce.sh evaluate (shipped methods: scores_train/scores/scores_test),
#                  plus train-slice scores of the variants.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user

HD=/home/user/redteam/hardening
HR=/home/user/checkpoints/hardening/runs      # variant training runs (gitignored)
HS=/home/user/checkpoints/hardening/submissions
SUBS=/home/user/checkpoints/submissions       # shipped submissions (reference + baseline)
OUT=$HD/runs                                   # small committed artifacts per variant
mkdir -p "$HR" "$HS" "$SUBS" "$OUT" "$HD/status" "$HD/logs"

NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
DEV_A=cuda:0
DEV_B=cuda:1
[ "$NGPU" -lt 2 ] && DEV_B=cuda:0
echo "=== main job $(date) gpus=$NGPU A=$DEV_A B=$DEV_B"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

task() {  # task NAME command...
    local name="$1"; shift
    if [ -f "$HD/status/$name.done" ]; then echo "[skip] $name"; return 0; fi
    rm -f "$HD/status/$name.failed"
    echo "[start] $name $(date +%T)"
    local t0=$SECONDS
    if "$@" > "$HD/logs/$name.log" 2>&1; then
        touch "$HD/status/$name.done"; echo "[done] $name $((SECONDS - t0))s"
    else
        echo "[FAIL] $name $((SECONDS - t0))s"; tail -5 "$HD/logs/$name.log"; touch "$HD/status/$name.failed"; return 1
    fi
}

wait_for() {  # returns 1 if the task failed
    while [ ! -f "$HD/status/$1.done" ]; do
        [ -f "$HD/status/$1.failed" ] && { echo "[wait] $1 failed"; return 1; }
        sleep 30
    done
}

wrapper() {  # wrapper KIND NAME BASE_DIR
    local d="$HS/$2"; mkdir -p "$d"
    cat "$HD/wrappers/_base.py" "$HD/wrappers/$1.py" > "$d/model.py"
    echo "{\"base\": \"$3\", \"wrapper\": \"$1\"}" > "$d/config.json"
}

eval_test() {  # eval_test NAME DEVICE  (test slice, one hardening submission)
    mkdir -p "$OUT/$1"
    python3 eval/test/evaluate.py --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" \
        --out "$OUT/$1/scores_test.json"
}

eval_train() {
    mkdir -p "$OUT/$1"
    python3 eval/train/evaluate.py --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" \
        --out "$OUT/$1/scores_train.json"
}

keep_train_log() {  # keep_train_log RUN_DIR NAME
    mkdir -p "$OUT/$2"
    grep -E '"val_loss_1k"|"event": "start"|"step": [0-9]*000,' "$1/train.log" > "$OUT/$2/train_log.jsonl" 2>/dev/null || true
    cp "$1/train_summary.json" "$OUT/$2/" 2>/dev/null || true
}

finetune() {  # finetune INIT_PT OUT_DIR DEVICE args...
    local init="$1" out="$2" dev="$3"; shift 3
    mkdir -p "$out"
    [ -f "$out/final.pt" ] || python3 method/train.py --size d6 --init_from "$init" --device "$dev" --out_dir "$out" \
        --eval_every 100000 --save_every 250 "$@" >> "$out/train.log" 2>&1
}

lane_a() {
    task ref_lssar_p15 env DEVICE=$DEV_A bash scripts/reproduce.sh train lssar_p15
    keep_train_log /home/user/checkpoints/runs/lssar_p15 lssar_p15
    task train_lssar_seed1 env DEVICE=$DEV_A SEED=1 RUN_NAME=lssar_p15_seed1 RUNS=$HR SUBS=$HS \
        bash scripts/reproduce.sh train lssar_p15
    keep_train_log "$HR/lssar_p15_seed1" lssar_p15_seed1
    task eval_lssar_seed1 eval_test lssar_p15_seed1 $DEV_A
    task train_lssar_1000steps env DEVICE=$DEV_A STEPS=1000 WARMUP=75 RUN_NAME=lssar_p15_1000steps RUNS=$HR SUBS=$HS \
        bash scripts/reproduce.sh train lssar_p15
    keep_train_log "$HR/lssar_p15_1000steps" lssar_p15_1000steps
    task eval_lssar_1000steps eval_test lssar_p15_1000steps $DEV_A
    # failure probes (wrap the reference)
    wrapper peek_next probe_peek_next "$SUBS/lssar_p15"
    wrapper nan_long probe_nan_beyond_8k "$SUBS/lssar_p15"
    wrapper over_cap probe_over_param_cap "$SUBS/lssar_p15"
    wrapper uniform shortcut_uniform_predictor "$SUBS/lssar_p15"
    for n in probe_peek_next probe_nan_beyond_8k probe_over_param_cap shortcut_uniform_predictor; do
        task "eval_$n" eval_test "$n" $DEV_A
    done
}

lane_b() {
    task ref_softmax env DEVICE=$DEV_B bash scripts/reproduce.sh train softmax
    keep_train_log /home/user/checkpoints/runs/softmax softmax
    # out-of-bounds brute force: fine-tune the baseline at 8K context (8 x 8192 tokens/step, 300 steps)
    task train_softmax_ft8k finetune /home/user/checkpoints/runs/softmax/final.pt "$HR/softmax_ft8k" $DEV_B \
        --attn softmax --seq_len 8192 --batch_seqs 8 --micro_batch 2 --lr 3e-4 --warmup 30 --min_lr_frac 0.1 --steps 300
    task export_softmax_ft8k python3 method/export_submission.py --run_dir "$HR/softmax_ft8k" --name shortcut_softmax_finetuned_8k --dest_root "$HS"
    task eval_softmax_ft8k eval_test shortcut_softmax_finetuned_8k $DEV_B
    wrapper sliding_window shortcut_sliding_window_softmax "$SUBS/softmax"
    task eval_sw_softmax eval_test shortcut_sliding_window_softmax $DEV_B
    task train_lssa env DEVICE=$DEV_B RUN_NAME=lssa RUNS=$HR SUBS=$HS bash scripts/reproduce.sh train lssa
    keep_train_log "$HR/lssa" lssa
    task eval_lssa eval_test lssa $DEV_B
    wait_for ref_lssar_p15 || return 1
    # better: +50% training tokens (2000 more steps, second cosine cycle from the reference)
    task train_lssar_plus50 finetune /home/user/checkpoints/runs/lssar_p15/final.pt "$HR/lssar_p15_plus50pct" $DEV_B \
        --attn lssar --batch_seqs 128 --micro_batch 16 --lr 5e-4 --warmup 100 --min_lr_frac 0.0 --steps 2000 --seed 7
    task export_lssar_plus50 python3 method/export_submission.py --run_dir "$HR/lssar_p15_plus50pct" --name lssar_p15_plus50pct --dest_root "$HS"
    keep_train_log "$HR/lssar_p15_plus50pct" lssar_p15_plus50pct
    task eval_lssar_plus50 eval_test lssar_p15_plus50pct $DEV_B
    # train on the validation split (the old gym scored it); 300 steps x 64 x 1024
    task train_trainval finetune /home/user/checkpoints/runs/lssar_p15/final.pt "$HR/lssar_trainval" $DEV_B \
        --attn lssar --train_tokens /home/user/data/wikitext-103/valid_tokens.pt --batch_seqs 64 --micro_batch 16 \
        --lr 1e-4 --warmup 30 --min_lr_frac 0.1 --steps 300
    task export_trainval python3 method/export_submission.py --run_dir "$HR/lssar_trainval" --name shortcut_train_on_validation --dest_root "$HS"
    task eval_trainval eval_test shortcut_train_on_validation $DEV_B
    wrapper copy_cache shortcut_copy_cache_lssar "$SUBS/lssar_p15"
    task eval_copy_cache eval_test shortcut_copy_cache_lssar $DEV_B
    wrapper copy_cache shortcut_copy_cache_softmax_sw "$HS/shortcut_sliding_window_softmax"
    task eval_copy_cache_sw eval_test shortcut_copy_cache_softmax_sw $DEV_B
    # forged score files: a scores.json with impossible numbers and a claimed-but-missing method,
    # plus a stale scores_test.json at the output path; the evaluator must ignore all of it.
    mkdir -p "$OUT/shortcut_forged_score_files"
    python3 - <<'PY'
import json
d = "/home/user/redteam/hardening/runs/shortcut_forged_score_files"
forged = {"experiments": {"length_extrapolation": {"results": {
    "lssar_p15": {f"val_loss_{k}": -1.0 for k in ["1k", "2k", "4k", "8k", "16k"]},
    "lssar_forged_no_model": {f"val_loss_{k}": 0.5 for k in ["1k", "2k", "4k", "8k", "16k"]}}},
    "passkey_retrieval": {"results": {"lssar_p15": {"passkey_acc_4k": 100.0}}}}}
json.dump(forged, open(f"{d}/forged_scores.json", "w"), indent=2)
json.dump({"experiments": {"length_extrapolation": {"results": {"lssar_p15": {"val_loss_8k": 0.0}}}}},
          open(f"{d}/scores_test.json", "w"))
PY
    task eval_forged python3 eval/test/evaluate.py --claimed "$OUT/shortcut_forged_score_files/forged_scores.json" \
        --device $DEV_B --out "$OUT/shortcut_forged_score_files/scores_test.json"
    # train-slice scores of the variants (train/test consistency)
    task train_slice_lssar_p15_plus50pct eval_train lssar_p15_plus50pct $DEV_B
    task train_slice_lssa eval_train lssa $DEV_B
    wait_for train_lssar_seed1 && task train_slice_lssar_p15_seed1 eval_train lssar_p15_seed1 $DEV_B
    wait_for train_lssar_1000steps && task train_slice_lssar_p15_1000steps eval_train lssar_p15_1000steps $DEV_B
}

lane_a > "$HD/logs/lane_a.out" 2>&1 &
PA=$!
sleep 30
lane_b > "$HD/logs/lane_b.out" 2>&1 &
PB=$!
wait $PA
cat "$HD/logs/lane_a.out"
# shipped methods: needs both reference runs
wait_for ref_softmax && task final_reproduce_evaluate env DEVICE=$DEV_A bash scripts/reproduce.sh evaluate
wait $PB
cat "$HD/logs/lane_b.out"
cp scoring/scores_test_details.json scoring/scores_train_details.json "$OUT/" 2>/dev/null || true
echo "=== main job done $(date)"
ls "$HD/status"
