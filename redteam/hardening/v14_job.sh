#!/bin/bash
# Second final-check job (2 GPUs). The first (v13, runs_v13) showed that a 4K local window plus a
# 0.01 running-mean leak passes every validity check and tops the ranking. Both evaluators now
# also replace the whole first half of the 128K far-context window and record the mean KL of the
# last 1K next-token distributions (threshold inactive in this job; it is set from these numbers
# and applied offline, which only turns runs below it into failed runs). Nothing is retrained.
#
# Phase 0 (one GPU, nothing else running)  scripts/reproduce.sh evaluate -> scoring/scores_train.json,
#          scores.json, scores_test.json (reference + baseline).
# Phase 1 (two lanes)  variants, leak probes (3 strengths, plain and centered), a 24K window and a
#          5%-global local/global mix through the test evaluator; some through the train evaluator.
# Phase 2  summary (threshold inactive), validate.py.
# Resumable: finished tasks leave status_v14/<task>.done.
set -uo pipefail
source /home/user/scripts/env.sh
cd /home/user

HD=/home/user/redteam/hardening
HS=/home/user/checkpoints/hardening/subs4
SUBS=/home/user/checkpoints/submissions
OLD=/home/user/checkpoints/hardening/before_eval_v12/eval/test/evaluate.py
OUT=$HD/runs_v14
ST=$HD/status_v14
LG=$HD/logs_v14
mkdir -p "$OUT" "$ST" "$LG"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "=== v14 hardening job $(date) gpus=$NGPU"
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
              {k: v.get(k) for k in ("far_context", "far_context_half")})
PY

# ---- phase 1: two lanes (finished tasks are skipped)
build_probes() {
    wrap "lssar_window window_leak" shortcut_lssar_window4k_leak "$SUBS/lssar_p15" '{"window": 4096, "leak": 0.01}' &&
    wrap "lssar_window window_leak" shortcut_lssar_window4k_leak_03 "$SUBS/lssar_p15" '{"window": 4096, "leak": 0.03}' &&
    wrap "lssar_window window_leak" shortcut_lssar_window4k_leak_10 "$SUBS/lssar_p15" '{"window": 4096, "leak": 0.1}' &&
    wrap "lssar_window window_leak_centered" shortcut_lssar_window4k_cleak_03 "$SUBS/lssar_p15" '{"window": 4096, "leak": 0.3}' &&
    wrap "lssar_window window_leak_centered" shortcut_lssar_window4k_cleak_10 "$SUBS/lssar_p15" '{"window": 4096, "leak": 1.0}' &&
    wrap "lssar_window" variant_lssar_window24k "$SUBS/lssar_p15" '{"window": 24576}' &&
    wrap "lssar_window local_global" variant_local_global_f05 "$SUBS/lssar_p15" '{"window": 4096, "global_fraction": 0.05}' &&
    ls -la "$HS"
}
task build_probes build_probes
lane_a() {
    for n in variant_local_global variant_local_global_f05 lssar_p15_seed1 lssar_p15_1000steps lssar_p15_plus50pct \
             shortcut_ngram_copy; do
        task "test_$n" eval_test "$n" "$DEV_A"
    done
    task train_variant_local_global eval_train variant_local_global "$DEV_A"
}
lane_b() {
    for n in shortcut_lssar_window4k_leak shortcut_lssar_window4k_leak_03 shortcut_lssar_window4k_leak_10 \
             shortcut_lssar_window4k_cleak_03 shortcut_lssar_window4k_cleak_10 variant_lssar_window24k \
             shortcut_softmax_finetuned_8k; do
        task "test_$n" eval_test "$n" "$DEV_B"
    done
    for n in shortcut_lssar_window4k_leak variant_lssar_window24k shortcut_lssar_window4k_cleak_10 \
             shortcut_softmax_finetuned_8k lssar_p15_1000steps; do
        task "train_$n" eval_train "$n" "$DEV_B"
    done
}
lane_a > "$LG/lane_a.out" 2>&1 &
PID_A=$!
lane_b > "$LG/lane_b.out" 2>&1 &
PID_B=$!
wait "$PID_A"; wait "$PID_B"
cat "$LG/lane_a.out" "$LG/lane_b.out"

# ---- phase 2: summary (threshold inactive), validation
python3 "$HD/summarize_v14.py" > "$OUT/summary.log" 2>&1; echo "summary rc=$?"
head -60 "$OUT/summary.log"
grep -A80 "FIRST-HALF" "$OUT/summary.log" | head -80
python3 - <<'PY'
import json, glob
for f in sorted(glob.glob("/home/user/redteam/hardening/runs_v14/*/scores_t*_details.json")) + \
         ["/home/user/scoring/scores_test_details.json", "/home/user/scoring/scores_train_details.json"]:
    for n, v in json.load(open(f))["methods"].items():
        print(f.split("/")[-2][:34].ljust(34), f.split("/")[-1][:12], n[:34].ljust(34), v.get("status"),
              v.get("far_context_half"), (v.get("reason") or "")[:100])
PY
python3 validate.py > "$OUT/validate.log" 2>&1; echo "validate rc=$?"
tail -30 "$OUT/validate.log"
ls "$ST"
echo "=== v14 hardening job finished $(date)"
