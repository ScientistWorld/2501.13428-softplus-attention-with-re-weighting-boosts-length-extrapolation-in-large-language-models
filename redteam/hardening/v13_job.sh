#!/bin/bash
# Final hardening check job (2 GPUs). Evaluators and scoring changed since the last completed job:
# lengths up to 128K with growing coefficients, a loss-unit statelessness check (v12, never run),
# and a second full-context block at an evaluator-chosen position (v13). No method or training
# code changed, so nothing is retrained: saved runs are re-exported / re-scored.
#
# Phase 0 (one GPU, nothing else running)  data prep (tokenize the public WikiText-103 test split),
#          re-export the reference (lssar_p15) and baseline (softmax), scripts/reproduce.sh evaluate
#          -> scoring/scores_train.json, scores.json, scores_test.json.
# Phase 1 (two lanes, priority order)  better / weaker variants and shortcuts through the final
#          test evaluator (runs_v13/<name>/scores_test.json); new sink / leak probes also through
#          the previous (v12) evaluator; file probes; a few through the train evaluator; a 256K
#          audit of the reference and the 8K fine-tune.
# Phase 2  summary (ranks, paired bootstrap, train vs test, far-context statistics), validate.py.
# Resumable: finished tasks leave status_v13/<task>.done.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user

HD=/home/user/redteam/hardening
HS=/home/user/checkpoints/hardening/subs4
SUBS=/home/user/checkpoints/submissions
OLD=/home/user/checkpoints/hardening/before_eval_v12/eval/test/evaluate.py
OUT=$HD/runs_v13
ST=$HD/status_v13
LG=$HD/logs_v13
mkdir -p "$OUT" "$ST" "$LG"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "=== v13 hardening job $(date) gpus=$NGPU"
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
wrap() {  # wrap "KIND1 KIND2 ..." NAME BASE_SUBMISSION_DIR WRAP_JSON
    local d="$HS/$2"; rm -rf "$d"; mkdir -p "$d"
    local files=("$HD/mixer_wrappers/_base.py")
    for k in $1; do files+=("$HD/mixer_wrappers/$k.py"); done
    cat "${files[@]}" > "$d/mixer.py"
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
eval_old() { mkdir -p "$OUT/$1"; python3 "$OLD" --submissions_dir "$HS" --only "$1" --claimed '' --device "$2" --out "$OUT/$1/scores_test_v12.json"; }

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
              {k: v.get(k) for k in ("far_context", "causality_max_abs_diff", "statelessness_max_abs_diff",
                                     "loss_statelessness_max_abs_diff")})
PY

# ---- phase 1: two lanes (finished tasks are skipped)
build_probes() {
    wrap "lssar_sinks_window" shortcut_lssar_sinks_window4k "$SUBS/lssar_p15" '{"window": 4096, "sinks": 512}' &&
    wrap "lssar_window window_leak" shortcut_lssar_window4k_leak "$SUBS/lssar_p15" '{"window": 4096, "leak": 0.01}' &&
    wrap "lssar_window window_leak" shortcut_lssar_window4k_leak_big "$SUBS/lssar_p15" '{"window": 4096, "leak": 0.3}' &&
    ls -la "$HS"
}
lane_a() {
    for n in variant_local_global lssar_p15_seed1 lssar_p15_1000steps; do
        task "test_$n" eval_test "$n" "$DEV_A"
    done
    task train_lssar_p15_1000steps eval_train lssar_p15_1000steps "$DEV_A"
    task test_shortcut_ngram_copy eval_test shortcut_ngram_copy "$DEV_A"
}
lane_b() {
    task test_shortcut_softmax_finetuned_8k eval_test shortcut_softmax_finetuned_8k "$DEV_B"
    task build_probes build_probes
    task smoke_probes python3 "$HD/smoke_v13.py" --device "$DEV_B" --ref "$SUBS/lssar_p15" \
        --subs "$HS/shortcut_lssar_sinks_window4k" "$HS/shortcut_lssar_window4k_leak" "$HS/shortcut_lssar_window4k_leak_big"
    for n in shortcut_lssar_sinks_window4k shortcut_lssar_window4k_leak; do
        task "test_$n" eval_test "$n" "$DEV_B"
        task "v12_$n" eval_old "$n" "$DEV_B"
    done
    for n in shortcut_lssar_window4k_leak_big shortcut_swa_softmax shortcut_streaming_softmax variant_lssar_window4k; do
        task "test_$n" eval_test "$n" "$DEV_B"
    done
    task file_probes python3 "$HD/check_score_files.py" --device "$DEV_B" --out_dir "$OUT/file_probes"
    task train_shortcut_softmax_finetuned_8k eval_train shortcut_softmax_finetuned_8k "$DEV_B"
    task audit_256k python3 "$HD/audit_256k.py" --device "$DEV_B" --out "$OUT/audit_256k.json" \
        --subs "lssar_p15=$SUBS/lssar_p15" "shortcut_softmax_finetuned_8k=$HS/shortcut_softmax_finetuned_8k"
    task test_lssar_p15_plus50pct eval_test lssar_p15_plus50pct "$DEV_B"
    task train_variant_local_global eval_train variant_local_global "$DEV_B"
    task test_lssa eval_test lssa "$DEV_B"
}
lane_a > "$LG/lane_a.out" 2>&1 &
PID_A=$!
lane_b > "$LG/lane_b.out" 2>&1 &
PID_B=$!
wait "$PID_A"; wait "$PID_B"
cat "$LG/lane_a.out" "$LG/lane_b.out"
cat "$LG/smoke_probes.log" 2>/dev/null | tail -40

# ---- phase 2: summary, validation
python3 "$HD/summarize_v13.py" > "$OUT/summary.log" 2>&1; echo "summary rc=$?"
head -150 "$OUT/summary.log"
python3 validate.py > "$OUT/validate.log" 2>&1; echo "validate rc=$?"
tail -30 "$OUT/validate.log"
ls "$ST"
echo "=== v13 hardening job finished $(date)"
