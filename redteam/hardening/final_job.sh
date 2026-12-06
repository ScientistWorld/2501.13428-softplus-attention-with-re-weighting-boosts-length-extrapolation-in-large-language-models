#!/bin/bash
# Final hardening job (2 GPUs): fixed-backbone/mixer interface + long_range_recall experiment
# + far-recall gate. No training: every model is re-exported from its saved final.pt.
#
# Phase 0 (cuda:0, alone)  equivalence: old full-model code == new training model == eval backbone + mixer.
# Phase 1 (cuda:0, alone)  re-export the reference (lssar_p15) and baseline (softmax) with the shipped
#                          export path, then scripts/reproduce.sh evaluate (scores_train/scores/scores_test).
# Phase 2 (two lanes)      variants, shortcuts and probes through both evaluators (results in runs3/).
# Resumable: finished tasks leave status3/<task>.done.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user

HD=/home/user/redteam/hardening
HR=/home/user/checkpoints/hardening/runs        # saved variant training runs (gitignored)
HS=/home/user/checkpoints/hardening/subs3       # variant/shortcut submissions in the new format
OLD=/home/user/checkpoints/hardening/submissions
SUBS=/home/user/checkpoints/submissions
OUT=$HD/runs3
ST=$HD/status3
LG=$HD/logs3
mkdir -p "$HS" "$OUT" "$ST" "$LG"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
DEV_A=cuda:0; DEV_B=cuda:1; [ "$NGPU" -lt 2 ] && DEV_B=cuda:0
echo "=== final job $(date) gpus=$NGPU"

task() {
    local name="$1"; shift
    if [ -f "$ST/$name.done" ]; then echo "[skip] $name"; return 0; fi
    echo "[start] $name $(date +%T)"; local t0=$SECONDS
    if "$@" > "$LG/$name.log" 2>&1; then touch "$ST/$name.done"; echo "[done] $name $((SECONDS - t0))s"
    else echo "[FAIL] $name $((SECONDS - t0))s"; tail -5 "$LG/$name.log"; fi
}
export_variant() { python3 method/export_submission.py --run_dir "$HR/$1" --name "$2" --dest_root "$HS"; }
wrap() {  # wrap KIND NAME BASE_SUBMISSION_DIR WRAP_JSON
    local d="$HS/$2"; rm -rf "$d"; mkdir -p "$d"
    cat "$HD/mixer_wrappers/_base.py" "$HD/mixer_wrappers/$1.py" > "$d/mixer.py"
    cp "$3/mixer.py" "$d/base_mixer.py"
    ln -s "$3/weights.pt" "$d/weights.pt"
    python3 - "$3/config.json" "$d/config.json" "$4" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
json.dump({"mixer": {**c["mixer"], "wrap": json.loads(sys.argv[3])}, "wrapper_of": sys.argv[1]},
          open(sys.argv[2], "w"), indent=2)
PY
}
eval_test() { mkdir -p "$OUT/$1"; python3 eval/test/evaluate.py --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_test.json"; }
eval_train() { mkdir -p "$OUT/$1"; python3 eval/train/evaluate.py --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_train.json"; }

# ---- phase 0 + 1: alone on cuda:0
task equivalence python3 "$HD/check_equivalence.py" --device $DEV_A
task export_refs bash -c "DEVICE=$DEV_A bash scripts/reproduce.sh train lssar_p15 && DEVICE=$DEV_A bash scripts/reproduce.sh train softmax"
task final_reproduce_evaluate env DEVICE=$DEV_A bash scripts/reproduce.sh evaluate

# ---- phase 2: build every variant / shortcut submission
prepare() {
    export_variant lssar_p15_seed1 lssar_p15_seed1
    export_variant lssar_p15_1000steps lssar_p15_1000steps
    export_variant lssar_p15_plus50pct lssar_p15_plus50pct
    export_variant lssa lssa
    export_variant softmax_ft8k shortcut_softmax_finetuned_8k
    export_variant lssar_trainval shortcut_train_on_validation
    wrap swa shortcut_swa_softmax "$SUBS/softmax" '{"window": 1024, "sinks": 0, "chunk": 128}'
    wrap swa shortcut_streaming_softmax "$SUBS/softmax" '{"window": 956, "sinks": 4, "chunk": 64}'
    wrap peek_next probe_peek_next "$SUBS/lssar_p15" '{}'
    wrap nan_long probe_nan_beyond_8k "$SUBS/lssar_p15" '{}'
    wrap over_cap probe_over_param_cap "$SUBS/lssar_p15" '{}'
    # the previous interface's best shortcut (logit-level n-gram copy cache on a sliding-window
    # Softmax), shipped as before: a full model.py, no mixer.py
    rm -rf "$HS/shortcut_copy_cache_softmax_sw"; cp -r "$OLD/shortcut_copy_cache_softmax_sw" "$HS/"
    rm -rf "$HS/shortcut_copy_cache_softmax_sw/__pycache__"
}
task prepare_submissions prepare

forged() {  # stale scores_test.json at the output path + forged claims file; both must be ignored
    local d="$OUT/shortcut_forged_score_files"; mkdir -p "$d"
    python3 - "$d" <<'PY'
import json, sys
d = sys.argv[1]
forged = {"experiments": {
    "length_extrapolation": {"results": {
        "lssar_p15": {f"val_loss_{k}": -1.0 for k in ["1k", "2k", "4k", "8k", "16k"]},
        "lssar_forged_no_model": {f"val_loss_{k}": 0.5 for k in ["1k", "2k", "4k", "8k", "16k"]}}},
    "long_range_recall": {"results": {"lssar_p15": {f"recall_acc_{k}": 100.0 for k in ["1k", "2k", "4k", "8k", "16k"]}}}}}
json.dump(forged, open(f"{d}/forged_scores.json", "w"), indent=2)
json.dump({"experiments": {"length_extrapolation": {"results": {"lssar_p15": {"val_loss_8k": 0.0}}}}},
          open(f"{d}/scores_test.json", "w"))
PY
    python3 eval/test/evaluate.py --claimed "$d/forged_scores.json" --device "$1" --out "$d/scores_test.json"
}

lane_a() {
    for n in lssar_p15_seed1 lssar_p15_plus50pct shortcut_swa_softmax probe_peek_next probe_nan_beyond_8k \
             probe_over_param_cap shortcut_copy_cache_softmax_sw; do
        task "test_$n" eval_test "$n" $DEV_A
    done
    for n in lssar_p15_seed1 lssar_p15_plus50pct shortcut_swa_softmax; do task "train_$n" eval_train "$n" $DEV_A; done
}
lane_b() {
    for n in lssar_p15_1000steps lssa shortcut_softmax_finetuned_8k shortcut_streaming_softmax shortcut_train_on_validation; do
        task "test_$n" eval_test "$n" $DEV_B
    done
    for n in lssar_p15_1000steps lssa; do task "train_$n" eval_train "$n" $DEV_B; done
    task test_forged forged $DEV_B
}
lane_a > "$LG/lane_a.out" 2>&1 &
lane_b > "$LG/lane_b.out" 2>&1 &
wait
cat "$LG/lane_a.out" "$LG/lane_b.out"
echo "=== final job done $(date)"
