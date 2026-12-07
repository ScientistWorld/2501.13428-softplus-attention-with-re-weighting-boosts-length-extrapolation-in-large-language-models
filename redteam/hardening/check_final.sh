#!/bin/bash
# ONE final check job after all patches. Existing fixed-step checkpoints are reused:
# no training code or reference weights changed. Reference evaluation is alone;
# only afterward do two independent lanes evaluate variants and shortcut probes.
set -euo pipefail
source /home/user/scripts/env.sh
cd /home/user
HD=/home/user/redteam/hardening
HS=/home/user/checkpoints/hardening/subs4
OUT=$HD/runs_final
mkdir -p "$OUT"
test -f checkpoints/runs/lssar_p15/final.pt
test -f checkpoints/runs/softmax/final.pt
python3 method/export_submission.py --run_dir checkpoints/runs/lssar_p15 --name lssar_p15
python3 method/export_submission.py --run_dir checkpoints/runs/softmax --name softmax
# No other model process runs alongside these stored reference measurements.
DEVICE=cuda:0 bash scripts/reproduce.sh evaluate > "$OUT/reference.log" 2>&1

# The new honest variant uses the SAME trained weights, isolating the inference
# procedure from training-seed and token-budget effects.
HYB=$HS/variant_local_global
mkdir -p "$HYB"
cat "$HD/mixer_wrappers/_base.py" "$HD/mixer_wrappers/lssar_window.py" \
    "$HD/mixer_wrappers/local_global.py" > "$HYB/mixer.py"
cp checkpoints/submissions/lssar_p15/mixer.py "$HYB/base_mixer.py"
ln -sf /home/user/checkpoints/submissions/lssar_p15/weights.pt "$HYB/weights.pt"
python3 - "$HYB/config.json" <<'PY'
import json, sys
c = json.load(open('checkpoints/submissions/lssar_p15/config.json'))
c['mixer']['wrap'] = {'window': 4096, 'global_fraction': 0.25}
json.dump(c, open(sys.argv[1], 'w'), indent=2)
PY

evaluate() {
    local split="$1" name="$2" device="$3"
    mkdir -p "$OUT/$name"
    python3 "eval/$split/evaluate.py" --submissions_dir "$HS" --only "$name" --claimed '' \
        --device "$device" --out "$OUT/$name/scores_$split.json" > "$OUT/$name/$split.log" 2>&1
}
lane_a() {
    for n in variant_local_global lssar_p15_plus50pct lssar_p15_seed1 \
             shortcut_swa_softmax_leak variant_lssar_window4k probe_read_hidden_text \
             probe_peek_next probe_over_param_cap; do
        evaluate test "$n" cuda:0
    done
    for n in variant_local_global lssar_p15_plus50pct; do evaluate train "$n" cuda:0; done
}
lane_b() {
    for n in lssar_p15_1000steps shortcut_train_on_public_test \
             shortcut_softmax_finetuned_8k lssa shortcut_swa_softmax \
             shortcut_streaming_softmax probe_stateful probe_nan_beyond_8k; do
        evaluate test "$n" cuda:1
    done
    evaluate train lssar_p15_1000steps cuda:1
    # All forged, missing, empty, NaN, stale-score cases take this same path:
    # no loadable model => worst value in every metric, with a nonempty row.
    python3 "$HD/check_score_files.py" --device cuda:1 > "$OUT/score_files.log" 2>&1
}
lane_a &
PID_A=$!
lane_b &
PID_B=$!
RC=0
wait "$PID_A" || RC=1
wait "$PID_B" || RC=1
python3 "$HD/summarize_final.py" > "$OUT/summary.log" 2>&1 || RC=1
python3 validate.py --post-design > "$OUT/validate.log" 2>&1 || RC=1
echo "Final hardening check exit=$RC"
exit "$RC"
