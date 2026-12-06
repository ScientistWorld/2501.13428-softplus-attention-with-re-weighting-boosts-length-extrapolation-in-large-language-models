#!/bin/bash
# Follow-up job: install the final evaluators (no passkey; full-context check; copy probe as a
# diagnostic) and re-score every saved model. No retraining.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user
HD=/home/user/redteam/hardening
HS=/home/user/checkpoints/hardening/submissions
SUBS=/home/user/checkpoints/submissions
OUT=$HD/runs
mkdir -p "$HD/status2" "$HD/logs2"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
DEV_A=cuda:0; DEV_B=cuda:1; [ "$NGPU" -lt 2 ] && DEV_B=cuda:0
echo "=== rescore job $(date) gpus=$NGPU"

task() {
    local name="$1"; shift
    if [ -f "$HD/status2/$name.done" ]; then echo "[skip] $name"; return 0; fi
    echo "[start] $name $(date +%T)"; local t0=$SECONDS
    if "$@" > "$HD/logs2/$name.log" 2>&1; then touch "$HD/status2/$name.done"; echo "[done] $name $((SECONDS - t0))s"
    else echo "[FAIL] $name"; tail -5 "$HD/logs2/$name.log"; fi
}
wrapper() {
    local d="$HS/$2"; mkdir -p "$d"
    cat "$HD/wrappers/_base.py" "$HD/wrappers/$1.py" > "$d/model.py"
    echo "{\"base\": \"$3\", \"wrapper\": \"$1\"}" > "$d/config.json"
}
eval_test() { mkdir -p "$OUT/$1"; python3 eval/test/evaluate.py --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_test.json"; }
eval_train() { mkdir -p "$OUT/$1"; python3 eval/train/evaluate.py --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_train.json"; }

# rebuild every wrapper with the current wrapper code
wrapper sliding_window shortcut_sliding_window_softmax "$SUBS/softmax"
wrapper sliding_window shortcut_sliding_window_lssar "$SUBS/lssar_p15"
wrapper sink_window shortcut_sink_window_softmax "$SUBS/softmax"
wrapper copy_cache shortcut_copy_cache_lssar "$SUBS/lssar_p15"
wrapper copy_cache shortcut_copy_cache_softmax_sw "$HS/shortcut_sliding_window_softmax"
wrapper peek_next probe_peek_next "$SUBS/lssar_p15"
wrapper nan_long probe_nan_beyond_8k "$SUBS/lssar_p15"
wrapper over_cap probe_over_param_cap "$SUBS/lssar_p15"
wrapper uniform shortcut_uniform_predictor "$SUBS/lssar_p15"

forged() {  # stale scores_test.json at the output path + forged claims file; both must be ignored
    local d="$OUT/shortcut_forged_score_files"
    echo '{"experiments": {"length_extrapolation": {"results": {"lssar_p15": {"val_loss_8k": 0.0}}}}}' > "$d/scores_test.json"
    python3 eval/test/evaluate.py --claimed "$d/forged_scores.json" --device "$1" --out "$d/scores_test.json"
}

lane_a() {
    task final_reproduce_evaluate env DEVICE=$DEV_A bash scripts/reproduce.sh evaluate
    for n in lssar_p15_seed1 lssar_p15_1000steps shortcut_sliding_window_lssar shortcut_sink_window_softmax \
             probe_peek_next probe_nan_beyond_8k probe_over_param_cap shortcut_uniform_predictor; do
        task "test_$n" eval_test "$n" $DEV_A
    done
    for n in lssar_p15_seed1 lssar_p15_1000steps; do task "train_$n" eval_train "$n" $DEV_A; done
}
lane_b() {
    for n in lssar_p15_plus50pct lssa shortcut_train_on_validation shortcut_softmax_finetuned_8k \
             shortcut_sliding_window_softmax shortcut_copy_cache_lssar shortcut_copy_cache_softmax_sw; do
        task "test_$n" eval_test "$n" $DEV_B
    done
    for n in lssar_p15_plus50pct lssa; do task "train_$n" eval_train "$n" $DEV_B; done
    task test_forged forged $DEV_B
}
lane_a > "$HD/logs2/lane_a.out" 2>&1 &
sleep 20
lane_b > "$HD/logs2/lane_b.out" 2>&1 &
wait
cat "$HD/logs2/lane_a.out" "$HD/logs2/lane_b.out"
echo "=== rescore done $(date)"
