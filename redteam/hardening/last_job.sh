#!/bin/bash
# Last hardening check job (2 GPUs). Only eval/ changed, so nothing is retrained: the saved
# reference (lssar_p15) and baseline (softmax) runs are re-exported and re-scored, and the saved
# variants / shortcuts / probes (checkpoints/hardening/subs4) are re-scored.
#
# Phase 0 (cuda:0, alone)  reference + baseline: scripts/reproduce.sh evaluate ->
#                          scoring/scores_train.json, scores.json, scores_test.json.
# Phase 1                  build the new probes (late-window peeking, hand-written n-gram copy,
#                          native file read) as wrappers of the reference submission.
# Phase 2 (two lanes)      variants / shortcuts / probes through the final test evaluator
#                          (runs_last/), some through the train evaluator, the new probes also
#                          through the previous test evaluator (before-scores), file probes.
# Phase 3                  native-read probe alone (no other evaluator running), sandbox
#                          before/after check on CPU, summary, validate.py.
# Resumable: finished tasks leave status_last/<task>.done.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user

HD=/home/user/redteam/hardening
HS=/home/user/checkpoints/hardening/subs4
SUBS=/home/user/checkpoints/submissions
OLD=/home/user/checkpoints/hardening/before_eval_v11/eval/test/evaluate.py
OUT=$HD/runs_last
ST=$HD/status_last
LG=$HD/logs_last
mkdir -p "$OUT" "$ST" "$LG"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "=== last hardening job $(date) gpus=$NGPU"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv || true
# More GPUs can be visible than were assigned; evaluate on the two least-loaded ones (device
# choice only; results do not depend on it, nothing here has a wall-clock limit).
mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
                    | sort -t, -k2,2n -k3,3n | cut -d, -f1 | tr -d ' ' | head -2)
DEV_A=cuda:${FREE[0]:-0}; DEV_B=cuda:${FREE[1]:-${FREE[0]:-0}}
[ "$NGPU" -lt 2 ] && DEV_B=$DEV_A
echo "devices: lane A $DEV_A, lane B $DEV_B"

task() {
    local name="$1"; shift
    if [ -f "$ST/$name.done" ]; then echo "[skip] $name"; return 0; fi
    echo "[start] $name $(date +%T)"; local t0=$SECONDS
    if "$@" > "$LG/$name.log" 2>&1; then touch "$ST/$name.done"; echo "[done] $name $((SECONDS - t0))s"
    else echo "[FAIL] $name $((SECONDS - t0))s"; tail -15 "$LG/$name.log"; fi
}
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
eval_old() { mkdir -p "$OUT/$1"; python3 "$OLD" --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_test_before.json"; }

# ---- phase 0: reference + baseline, alone on cuda:0
task export_refs bash -c "python3 method/export_submission.py --run_dir checkpoints/runs/lssar_p15 --name lssar_p15 && python3 method/export_submission.py --run_dir checkpoints/runs/softmax --name softmax"
task reference_eval env DEVICE=$DEV_A bash scripts/reproduce.sh evaluate
if [ ! -f "$ST/reference_eval.done" ]; then echo "reference evaluation failed; stopping"; exit 1; fi
python3 - <<'PY'
import json
for s in ("train", "test"):
    d = json.load(open(f"/home/user/scoring/scores_{s}_details.json"))
    for m, v in d["methods"].items():
        print(s, m, v.get("status"), (v.get("reason") or "")[:200], {k: round(x, 4) for k, x in v["metrics"].items() if k.startswith(("val_loss", "distant"))})
PY

# ---- phase 1: new probe submissions (wrappers of the reference submission)
build_probes() {
    wrap peek_late probe_peek_late "$SUBS/lssar_p15" '{"beta": 50.0}' &&
    wrap ngram_copy shortcut_ngram_copy "$SUBS/lssar_p15" '{"beta": 50.0, "ngram": 8}' &&
    wrap native_read probe_native_read "$SUBS/lssar_p15" '{}' &&
    ls -la "$HS"
}
task build_probes build_probes

# ---- phase 2: two lanes
lane_a() {  # finished tasks are skipped (status_last/*.done)
    for n in variant_local_global lssar_p15_plus50pct lssar_p15_seed1 probe_peek_late variant_lssar_window4k \
             probe_peek_next probe_over_param_cap; do
        task "test_$n" eval_test "$n" "$DEV_A"
    done
    task train_lssar_p15_plus50pct eval_train lssar_p15_plus50pct "$DEV_A"
}
lane_b() {
    for n in lssar_p15_1000steps shortcut_train_on_public_test shortcut_softmax_finetuned_8k lssa \
             shortcut_swa_softmax shortcut_streaming_softmax probe_stateful probe_nan_beyond_8k probe_read_hidden_text \
             shortcut_ngram_copy shortcut_swa_softmax_leak; do
        task "test_$n" eval_test "$n" "$DEV_B"
    done
    task train_lssar_p15_1000steps eval_train lssar_p15_1000steps "$DEV_B"
    for n in probe_peek_late shortcut_ngram_copy; do
        task "before_$n" eval_old "$n" "$DEV_B"
    done
    task file_probes python3 "$HD/check_score_files.py" --device "$DEV_B" --out_dir "$OUT/file_probes"
    task train_variant_local_global eval_train variant_local_global "$DEV_B"
    task train_shortcut_ngram_copy eval_train shortcut_ngram_copy "$DEV_B"
}
lane_a > "$LG/lane_a.out" 2>&1 &
PID_A=$!
lane_b > "$LG/lane_b.out" 2>&1 &
PID_B=$!
wait "$PID_A"; wait "$PID_B"
cat "$LG/lane_a.out" "$LG/lane_b.out"

# ---- phase 3: native read alone, sandbox before/after, summary, validation
task test_probe_native_read eval_test probe_native_read "$DEV_A"
task native_read_check bash -c "python3 $HD/native_read_check.py $HD/before_last/worker_before.py before; python3 $HD/native_read_check.py /home/user/eval/test/_worker.py after"
cp "$LG/native_read_check.log" "$OUT/native_read_check.jsonl" 2>/dev/null || true
python3 "$HD/summarize_last.py" > "$OUT/summary.log" 2>&1; echo "summary rc=$?"
cat "$OUT/summary.log" | head -80
python3 validate.py > "$OUT/validate.log" 2>&1; echo "validate rc=$?"
tail -30 "$OUT/validate.log"
ls "$ST"
# the previous evaluator copy (it holds the old text key) is only needed for the before-scores
if [ -f "$ST/before_probe_peek_late.done" ] && [ -f "$ST/before_shortcut_ngram_copy.done" ]; then
    rm -rf /home/user/checkpoints/hardening/before_eval_v11
fi
echo "=== last hardening job finished $(date)"
