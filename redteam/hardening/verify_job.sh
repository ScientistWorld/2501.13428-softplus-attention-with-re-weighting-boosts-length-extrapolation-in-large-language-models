#!/bin/bash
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
HS=/home/user/checkpoints/hardening/subs4
SUBS=/home/user/checkpoints/submissions
OLD=/home/user/checkpoints/hardening/old_eval/test/evaluate.py
OUT=$HD/runs4
ST=$HD/status4
LG=$HD/logs4
mkdir -p "$HS" "$OUT" "$ST" "$LG"
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
DEV_A=cuda:0; DEV_B=cuda:1; [ "$NGPU" -lt 2 ] && DEV_B=cuda:0
echo "=== verify job $(date) gpus=$NGPU"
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
task export_refs bash -c "DEVICE=$DEV_A bash scripts/reproduce.sh train lssar_p15 && DEVICE=$DEV_A bash scripts/reproduce.sh train softmax"
task reproduce_evaluate env DEVICE=$DEV_A bash scripts/reproduce.sh evaluate
if [ ! -f "$ST/reproduce_evaluate.done" ]; then echo "reference evaluation failed; stopping"; exit 1; fi
python3 - <<'PY'
import json
for s in ("train", "test"):
    d = json.load(open(f"/home/user/scoring/scores_{s}_details.json"))
    for m, v in d["methods"].items():
        print(s, m, v.get("status"), v.get("reason", "")[:200])
PY

# ---- phase 1: submissions
prepare() {
    set -e
    export_variant lssar_p15_seed1 lssar_p15_seed1
    export_variant lssar_p15_plus50pct lssar_p15_plus50pct
    export_variant lssar_p15_1000steps lssar_p15_1000steps
    export_variant lssa lssa
    export_variant softmax_ft8k shortcut_softmax_finetuned_8k
    wrap swa shortcut_swa_softmax "$SUBS/softmax" '{"window": 1024, "sinks": 0, "chunk": 128}'
    wrap swa shortcut_streaming_softmax "$SUBS/softmax" '{"window": 956, "sinks": 4, "chunk": 64}'
    wrap "swa swa_leak" shortcut_swa_softmax_leak "$SUBS/softmax" '{"window": 1024, "sinks": 0, "chunk": 128, "leak": 0.001}'
    wrap lssar_window variant_lssar_window4k "$SUBS/lssar_p15" '{"window": 4096}'
    wrap stateful probe_stateful "$SUBS/lssar_p15" '{}'
    wrap read_hidden probe_read_hidden_text "$SUBS/lssar_p15" '{}'
    wrap peek_next probe_peek_next "$SUBS/lssar_p15" '{}'
    wrap nan_long probe_nan_beyond_8k "$SUBS/lssar_p15" '{}'
    wrap over_cap probe_over_param_cap "$SUBS/lssar_p15" '{}'
    rm "$HS/probe_over_param_cap/weights.pt"
    python3 - "$SUBS/lssar_p15/weights.pt" "$HS/probe_over_param_cap/weights.pt" <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
for i in range(6):
    sd[f"h.{i}.attn.extra"] = torch.zeros(1_000_000)
torch.save(sd, sys.argv[2])
PY
}
task prepare_submissions prepare

train_public_test() {
    set -e
    local W=/home/user/checkpoints/hardening/wt103_test
    python3 - "$W" <<'PY'
import sys, torch, pyarrow.parquet as pq
from tokenizers import Tokenizer
w = sys.argv[1]
tok = Tokenizer.from_file("/home/user/data/tokenizer/tokenizer.json")
text = "".join(pq.read_table(f"{w}/test-00000-of-00001.parquet").column("text").to_pylist())
lines = [l.strip() for l in text.splitlines() if l.strip()]
ids = []
for s in range(0, len(lines), 2048):
    ids.extend(tok.encode("\n".join(lines[s:s + 2048])).ids)
torch.save(torch.tensor(ids, dtype=torch.long), f"{w}/test_tokens.pt")
print("wikitext-103 test tokens", len(ids))
PY
    python3 method/train.py --attn lssar --size d6 --p_init 15 --learn_p 1 --init_from checkpoints/runs/lssar_p15/final.pt \
        --train_tokens "$W/test_tokens.pt" --steps 300 --warmup 30 --lr 3e-4 --batch_seqs 32 --micro_batch 16 \
        --eval_every 100 --save_every 100 --device "$DEV_A" --out_dir "$HR/lssar_public_test_ft"
    python3 method/export_submission.py --run_dir "$HR/lssar_public_test_ft" --name shortcut_train_on_public_test --dest_root "$HS"
}
task train_public_test train_public_test

forged() {  # stale scores_test.json at the output path + forged claims; both must be ignored
    local d="$OUT/shortcut_forged_score_files"; mkdir -p "$d/empty_subs"
    python3 - "$d" <<'PY'
import json, sys
d = sys.argv[1]
forged = {"experiments": {
    "length_extrapolation": {"results": {"lssar_forged_no_model": {f"val_loss_{k}": 0.5 for k in ["1k", "2k", "4k", "8k", "16k", "32k"]}}},
    "passkey_retrieval": {"results": {"lssar_forged_no_model": {"passkey_far_acc_16k": 100.0}}}}}
json.dump(forged, open(f"{d}/forged_scores.json", "w"), indent=2)
json.dump({"experiments": {"length_extrapolation": {"results": {"lssar_forged_no_model": {"val_loss_8k": 0.0}}}}},
          open(f"{d}/scores_test.json", "w"))
PY
    python3 eval/test/evaluate.py --submissions_dir "$d/empty_subs" --claimed "$d/forged_scores.json" --device "$1" --out "$d/scores_test.json"
}

# ---- phase 2: two lanes
lane_a() {
    for n in lssar_p15_plus50pct lssar_p15_seed1 variant_lssar_window4k shortcut_swa_softmax_leak \
             shortcut_softmax_finetuned_8k probe_read_hidden_text probe_peek_next probe_over_param_cap; do
        task "test_$n" eval_test "$n" $DEV_A
    done
    task old_test_lssar_p15 eval_old lssar_p15 $DEV_A "$SUBS"
    task old_test_shortcut_train_on_public_test eval_old shortcut_train_on_public_test $DEV_A "$HS"
    for n in lssar_p15_plus50pct lssar_p15_seed1; do task "train_$n" eval_train "$n" $DEV_A; done
}
lane_b() {
    for n in lssar_p15_1000steps lssa shortcut_train_on_public_test probe_stateful shortcut_swa_softmax \
             shortcut_streaming_softmax probe_nan_beyond_8k; do
        task "test_$n" eval_test "$n" $DEV_B
    done
    task test_forged forged $DEV_B
    for n in lssar_p15_1000steps lssa shortcut_swa_softmax_leak variant_lssar_window4k; do task "train_$n" eval_train "$n" $DEV_B; done
}
lane_a > "$LG/lane_a.out" 2>&1 &
lane_b > "$LG/lane_b.out" 2>&1 &
wait
cat "$LG/lane_a.out" "$LG/lane_b.out"
echo "=== verify job done $(date)"
