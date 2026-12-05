# shellcheck shell=bash
# train_and_score DIR MODEL_TYPE MAX_STEPS SEED METHOD_NAME
#
# Trains with the shipped method/train.py, using the configuration that produced the
# gym's reference LSSAR checkpoint (gpt2-s, batch 8, seq 1024, lr 1e-4, warmup 100,
# eval every 200 steps, best-on-validation checkpoint), but with the method/ code as
# shipped today. Resumes from the last step checkpoint if the job died. Then evaluates
# the best checkpoint with the shipped protocol, formats it with eval/evaluate_model.py
# (scoring/scores.json format) and runs the hidden test.

train_and_score() {
    local dir="$1" mt="$2" steps="$3" seed="$4" name="$5"
    local ck="$RT_CKPT_ROOT/$(basename "$dir")"
    mkdir -p "$ck"
    if [ ! -f "$ck/${mt}_results.json" ]; then
        local resume=()
        local last
        last=$(ls -t "$ck"/"${mt}"_step*.pt 2>/dev/null | head -1 || true)
        if [ -n "$last" ]; then
            resume=(--resume "$last")
            echo "[train_and_score] resuming from $last"
        fi
        python3 -m method.train \
            --model_type "$mt" --model_size gpt2-s --p 15.0 --seq_len 1024 \
            --batch_size 8 --eval_batch_size 4 --lr 1e-4 --warmup_steps 100 \
            --max_steps "$steps" --eval_every 200 --eval_batches 8 \
            --save_every 1000 --save_optimizer_state --keep_last_step_checkpoints 1 \
            --seed "$seed" --train_tokens "$TRAIN_TOKENS" --val_tokens "$VAL_TOKENS" \
            --checkpoint_dir "$ck" --output_dir "$ck" "${resume[@]}" >> "$ck/train.log" 2>&1
    fi
    grep -E "^step=|Parameters|Training " "$ck/train.log" > "$dir/train_eval_lines.txt" || true
    cp "$ck/${mt}_results.json" "$dir/train_results.json"
    python3 "$RT/lib/evalckpt.py" --checkpoint "$ck/${mt}_best.pt" --model_type "$mt" \
        --out_raw "$dir/raw_metrics.json" > "$dir/eval.log" 2>&1
    python3 -m eval.evaluate_model "$dir/raw_metrics.json" "$name" "$dir/scores.json" >> "$dir/eval.log" 2>&1
    hidden_test "$dir"
    # Diagnostic only (not part of the hidden test): the same checkpoint on 11 validation
    # offsets plus the matched-text measurement, to compare a larger fixed protocol.
    python3 "$RT/lib/window_noise.py" --checkpoint "$ck/${mt}_best.pt" --model_type "$mt" \
        --out "$dir/window_noise.json" > "$dir/window_noise.log" 2>&1 || echo "window_noise failed"
}
