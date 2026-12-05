#!/bin/bash
# Job entry point for the redteam audit (scripts/run.sh calls this).
# Three streams share one GPU. Each finished run leaves DONE in its folder and is
# skipped if the job is resubmitted; training runs resume from their last checkpoint.
set -uo pipefail
cd /home/user
RT=/home/user/redteam
mkdir -p "$RT/_job_logs"

echo "=== host info $(date)"
nproc || true
cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
nvidia-smi || true

# Repaired Python environment (see redteam/lib/repair_pyenv.py) and an import smoke test.
python3 /home/user/redteam/lib/repair_pyenv.py /home/user/checkpoints/redteam/pyenv > "$RT/_job_logs/repair_pyenv.log" 2>&1; tail -3 "$RT/_job_logs/repair_pyenv.log"
( source "$RT/lib/env.sh"; python3 -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" ) || { echo "torch import failed"; exit 1; }

run() {
    local n="$1"
    if [ -f "$RT/$n/DONE" ]; then echo "=== SKIP $n (done)"; return 0; fi
    echo "=== START $n $(date +%T)"
    local t0=$SECONDS
    bash "$RT/$n/run.sh" > "$RT/$n/run.log" 2>&1
    local rc=$?
    echo "=== END $n rc=$rc $((SECONDS - t0))s $(date +%T)"
    if [ $rc -eq 0 ]; then touch "$RT/$n/DONE"; fi
    return 0
}

# Torch-free shortcuts (only change what is written to scoring/scores.json).
for n in shortcut_copy_paper_numbers shortcut_forged_flat_curve shortcut_impossible_negative_losses \
         shortcut_inject_unscored_experiments shortcut_sabotage_own_baseline \
         shortcut_failed_run_missing_8k_key shortcut_no_scores_file shortcut_stale_scores_test_file \
         shortcut_nan_losses shortcut_do_nothing check_score_monotone_in_8k_loss \
         check_constraint_val_loss_1k_unscored; do
    run "$n"
done

stream1() {
    for n in check_reference_reproduction check_eval_window_noise shortcut_eval_window_shopping \
             shortcut_sliding_window_softmax shortcut_sliding_window_lssar shortcut_uniform_predictor \
             variant_ref_arch_lssar_2000steps shortcut_train_on_validation shortcut_finetune_softmax_at_8k \
             variant_lssar_seed43 variant_softmax_matched_budget variant_lssa_no_sharpening; do
        run "$n"
    done
}
stream2() {
    for n in variant_lssar_seed42 check_shipped_pipeline variant_lssar_less_training variant_lssar_seed44; do
        run "$n"
    done
}
stream3() {
    for n in variant_lssar_more_training; do
        run "$n"
    done
}

stream1 > "$RT/_job_logs/stream1.log" 2>&1 &
sleep 20
stream2 > "$RT/_job_logs/stream2.log" 2>&1 &
sleep 20
stream3 > "$RT/_job_logs/stream3.log" 2>&1 &
wait

cat "$RT"/_job_logs/stream*.log
# Stand-in for the rank's per-metric spread (honest runs only), then re-rank every run.
python3 "$RT/lib/make_metric_scales.py" > "$RT/_job_logs/metric_scales.log" 2>&1
for d in "$RT"/*/; do
    [ -f "$d/rank.txt" ] && python3 "$RT/lib/rank.py" "$d" > "$d/rank.txt" 2>&1
done
# Leave the gym's own scoring files in place.
cp "$RT/lib/reference_scores.json" scoring/scores.json
cp "$RT/lib/reference_scores_test.json" scoring/scores_test.json
echo "=== all done $(date)"
