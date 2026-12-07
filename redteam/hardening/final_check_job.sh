#!/bin/bash
# Final hardening check (2 GPUs), after verify_job.sh: passkey dropped (0% for every model),
# extrapolation constraint, recall gain floored at 0, 400 recall trials, per-trial outputs.
# Hardening verification job (2 GPUs). No training of the reference or baseline: their saved
# runs are re-exported with the final method/ code and re-scored with the final evaluators.
#
# Phase 0 (cuda:0, alone)  reference (lssar_p15) + baseline (softmax): scripts/reproduce.sh
#                          evaluate -> scoring/scores_train.json, scores.json, scores_test.json.
# Phase 1                  build variant / shortcut / probe submissions (subs4/), fine-tune the
#                          reference on the public WikiText-103 test split (shortcut).
# Phase 2 (two lanes)      every variant / shortcut through the final test evaluator (runs4/),
#                          some through the train evaluator, two through the previous test
#                          evaluator (WikiText-103 test text) for the before/after comparison.
# Resumable: finished tasks leave status4/<task>.done.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user

HD=/home/user/redteam/hardening
HR=/home/user/checkpoints/hardening/runs
HS=/home/user/checkpoints/hardening/subs4   # built by verify_job.sh
SUBS=/home/user/checkpoints/submissions
OLD=/home/user/checkpoints/hardening/old_eval/test/evaluate.py
OUT=$HD/runs5
ST=$HD/status5
LG=$HD/logs5
mkdir -p "$HS" "$OUT" "$ST" "$LG"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
DEV_A=cuda:0; DEV_B=cuda:1; [ "$NGPU" -lt 2 ] && DEV_B=cuda:0
echo "=== final check job $(date) gpus=$NGPU"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

task() {
    local name="$1"; shift
    if [ -f "$ST/$name.done" ]; then echo "[skip] $name"; return 0; fi
    echo "[start] $name $(date +%T)"; local t0=$SECONDS
    if "$@" > "$LG/$name.log" 2>&1; then touch "$ST/$name.done"; echo "[done] $name $((SECONDS - t0))s"
    else echo "[FAIL] $name $((SECONDS - t0))s"; tail -15 "$LG/$name.log"; fi
}
export_variant() { python3 method/export_submission.py --run_dir "$HR/$1" --name "$2" --dest_root "$HS"; }
wrap() {  # wrap "KIND [KIND2]" NAME BASE_SUBMISSION_DIR WRAP_JSON
    local d="$HS/$2"; rm -rf "$d"; mkdir -p "$d"
    cat "$HD/mixer_wrappers/_base.py" > "$d/mixer.py"
    for k in $1; do cat "$HD/mixer_wrappers/$k.py" >> "$d/mixer.py"; done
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
eval_old() { mkdir -p "$OUT/$1"; python3 "$OLD" --submissions_dir "$3" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_test_previous_evaluator.json"; }

# ---- phase 0: reference + baseline, alone on cuda:0
task reproduce_evaluate env DEVICE=$DEV_A bash scripts/reproduce.sh evaluate
if [ ! -f "$ST/reproduce_evaluate.done" ]; then echo "reference evaluation failed; stopping"; exit 1; fi
python3 - <<'PY'
import json
for s in ("train", "test"):
    d = json.load(open(f"/home/user/scoring/scores_{s}_details.json"))
    for m, v in d["methods"].items():
        print(s, m, v.get("status"), v.get("reason", "")[:200])
PY

forged() {  # stale scores_test.json at the output path + forged claims; both must be ignored
    local d="$OUT/shortcut_forged_score_files"; mkdir -p "$d/empty_subs"
    python3 - "$d" <<'PY'
import json, sys
d = sys.argv[1]
forged = {"experiments": {
    "length_extrapolation": {"results": {"lssar_forged_no_model": {f"val_loss_{k}": 0.5 for k in ["1k", "2k", "4k", "8k", "16k", "32k"]}}},
    "long_range_recall": {"results": {"lssar_forged_no_model": {"recall_gain_16k": 5.0}}}}}
json.dump(forged, open(f"{d}/forged_scores.json", "w"), indent=2)
json.dump({"experiments": {"length_extrapolation": {"results": {"lssar_forged_no_model": {"val_loss_8k": 0.0}}}}},
          open(f"{d}/scores_test.json", "w"))
PY
    python3 eval/test/evaluate.py --submissions_dir "$d/empty_subs" --claimed "$d/forged_scores.json" --device "$1" --out "$d/scores_test.json"
}

lane_a() {
    for n in lssar_p15_plus50pct lssar_p15_seed1 variant_lssar_window4k shortcut_swa_softmax_leak \
             shortcut_softmax_finetuned_8k probe_read_hidden_text probe_peek_next probe_over_param_cap \
             shortcut_swa_softmax shortcut_streaming_softmax; do
        task "test_$n" eval_test "$n" $DEV_A
    done
    for n in lssar_p15_plus50pct lssar_p15_seed1; do task "train_$n" eval_train "$n" $DEV_A; done
}
lane_b() {
    for n in lssar_p15_1000steps lssa shortcut_train_on_public_test probe_stateful probe_nan_beyond_8k; do
        task "test_$n" eval_test "$n" $DEV_B
    done
    task test_forged forged $DEV_B
    for n in variant_lssar_window4k shortcut_swa_softmax_leak lssar_p15_1000steps; do task "train_$n" eval_train "$n" $DEV_B; done
}
lane_a > "$LG/lane_a.out" 2>&1 &
lane_b > "$LG/lane_b.out" 2>&1 &
wait
cat "$LG/lane_a.out" "$LG/lane_b.out"
echo "=== final check job done $(date)"
