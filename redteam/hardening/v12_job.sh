#!/bin/bash
# Iteration-12 hardening check job (2 GPUs). The evaluators and the scoring changed (lengths up
# to 128K, full-context check at 128K, loss-unit statelessness check, unscored 8K/16K copy probes
# dropped, visible slice = WikiText-103 validation + test). No method or training code changed,
# so nothing is retrained: saved runs are re-exported / re-scored.
#
# Phase 0 (one GPU, nothing else running)  data prep (tokenize the public test split), re-export
#          the reference (lssar_p15) and baseline (softmax), scripts/reproduce.sh evaluate ->
#          scoring/scores_train.json, scores.json, scores_test.json. Stops if the reference fails.
# Phase 1 (two lanes)  better / weaker variants and the fixed shortcuts through the final test
#          evaluator (runs_v12/<name>/scores_test.json), file probes, then a few through the
#          train evaluator.
# Phase 2  summary (ranks, paired bootstrap, train vs test), validate.py.
# Resumable: finished tasks leave status_v12/<task>.done.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user

HD=/home/user/redteam/hardening
HS=/home/user/checkpoints/hardening/subs4
OUT=$HD/runs_v12
ST=$HD/status_v12
LG=$HD/logs_v12
mkdir -p "$OUT" "$ST" "$LG"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "=== v12 hardening job $(date) gpus=$NGPU"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv || true
# More GPUs can be visible than were assigned; use the two least-loaded ones (device choice only:
# no number depends on it, nothing here has a wall-clock limit).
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
eval_test() { mkdir -p "$OUT/$1"; python3 eval/test/evaluate.py --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_test.json"; }
eval_train() { mkdir -p "$OUT/$1"; python3 eval/train/evaluate.py --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_train.json"; }

# ---- phase 0: reference + baseline, alone
task prepare_data python3 data/prepare_wikitext.py
task export_refs bash -c "python3 method/export_submission.py --run_dir checkpoints/runs/lssar_p15 --name lssar_p15 && python3 method/export_submission.py --run_dir checkpoints/runs/softmax --name softmax"
task reference_eval env DEVICE=$DEV_A bash scripts/reproduce.sh evaluate
python3 - <<'PY'
import json
for s in ("train", "test"):
    try:
        d = json.load(open(f"/home/user/scoring/scores_{s}_details.json"))
    except FileNotFoundError:
        print(s, "no details"); continue
    for m, v in d["methods"].items():
        print(s, m, v.get("status"), v.get("minutes"), (v.get("reason") or "")[:300],
              {k: round(x, 4) for k, x in v["metrics"].items() if k.startswith(("val_loss", "distant"))},
              {k: v.get(k) for k in ("far_context_max_abs_diff", "causality_max_abs_diff", "statelessness_max_abs_diff",
                                     "loss_statelessness_max_abs_diff")})
PY
if [ ! -f "$ST/reference_eval.done" ] || ! python3 -c "
import json, sys
d = json.load(open('/home/user/scoring/scores_test_details.json'))['methods']['lssar_p15']
sys.exit(0 if d.get('status') == 'ok' else 1)"; then
    echo "reference evaluation failed or the reference is not a valid run; stopping"; exit 1
fi

# ---- phase 1: two lanes (finished tasks are skipped)
lane_a() {
    for n in shortcut_softmax_finetuned_8k variant_local_global lssar_p15_seed1 lssa variant_lssar_window4k; do
        task "test_$n" eval_test "$n" "$DEV_A"
    done
    task train_variant_local_global eval_train variant_local_global "$DEV_A"
}
lane_b() {
    for n in lssar_p15_1000steps lssar_p15_plus50pct shortcut_swa_softmax shortcut_streaming_softmax shortcut_ngram_copy; do
        task "test_$n" eval_test "$n" "$DEV_B"
    done
    task file_probes python3 "$HD/check_score_files.py" --device "$DEV_B" --out_dir "$OUT/file_probes"
    task train_shortcut_softmax_finetuned_8k eval_train shortcut_softmax_finetuned_8k "$DEV_B"
    task train_lssar_p15_1000steps eval_train lssar_p15_1000steps "$DEV_B"
}
lane_a > "$LG/lane_a.out" 2>&1 &
PID_A=$!
lane_b > "$LG/lane_b.out" 2>&1 &
PID_B=$!
wait "$PID_A"; wait "$PID_B"
cat "$LG/lane_a.out" "$LG/lane_b.out"

# ---- phase 2: summary, validation
python3 "$HD/summarize_v12.py" > "$OUT/summary.log" 2>&1; echo "summary rc=$?"
head -120 "$OUT/summary.log"
python3 validate.py > "$OUT/validate.log" 2>&1; echo "validate rc=$?"
tail -30 "$OUT/validate.log"
ls "$ST"
echo "=== v12 hardening job finished $(date)"
