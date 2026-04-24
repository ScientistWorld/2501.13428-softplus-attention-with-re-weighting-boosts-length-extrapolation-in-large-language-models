# Design Notes - Train/Test Split for 2501.13428

## Iterations Summary

### Iteration 9 (current)
Ran the split harness through `scripts/run.sh` and populated the official train/test baseline files.

**Observed results:**
1. Both `scoring/scores_train.json` and `scoring/scores_test.json` were written successfully for the official `length_extrapolation` experiment.
2. Method sets match exactly across slices: `lssar_p15`, `softmax`.
3. The held-out slice is meaningfully different but not collapsed:
   - `lssar_p15`: range 0.051 (train) vs 0.066 (test)
   - `softmax`: range 0.270 (train) vs 0.427 (test)

**Evaluator fixes shipped with the run:**
1. `scripts/run.sh` now executes the split evaluators directly instead of the old auxiliary 124M checkpoint re-evaluation path.
2. The slice scorers only emit experiments actually present in the raw baseline file.
3. The slice scorers now retain `loss_range_1k_to_8k` as the shared ranking key required by the benchmark validator, while also exposing the explicit slice-local metrics `loss_range_train_1k_to_4k` and `loss_range_test_2k_to_8k` so the actual probe remains transparent.
4. Saturated all-zero experiments are no longer silently hidden by the scorers.

**Conclusion:**
- The current official gym remains a one-experiment split on length extrapolation.
- The split is now auditable and usable as an anti-shortcut baseline.
- Passkey retrieval and downstream tasks remain excluded from the official gym because the reproduced raw score file does not provide meaningful scored results for them.

### Iteration 8
Improved the train/test evaluation split to cover all 3 paper experiments:

**Improvements made:**
1. Extended `reference.json` with train/test split metrics for all experiments:
   - `passkey_retrieval`: Added train metrics (avg 1k/1k5, stability) and test metrics (avg 4k/8k, decay)
   - `downstream_tasks`: Added train metrics (common benchmarks avg/min) and test metrics (rare benchmarks avg/spread)

2. Updated `eval/train/score_slice.py` to score all experiments:
   - `length_extrapolation`: val_loss_1k, val_loss_4k → loss_range_train, relative_increase
   - `passkey_retrieval`: accuracy_1k, accuracy_1k5 → train_avg, stability
   - `downstream_tasks`: arc_e/c/hellaswag/piqa → train_avg, train_min

3. Updated `eval/test/score_slice.py` to score all experiments:
   - `length_extrapolation`: val_loss_2k, val_loss_8k → loss_range_test, relative_increase
   - `passkey_retrieval`: accuracy_4k, accuracy_8k → test_avg, decay_from_1k5
   - `downstream_tasks`: mmlu/sciq/summscreen → test_avg, test_spread

**Current state:**
- `scoring/scores_train.json` and `scoring/scores_test.json` only contain `length_extrapolation` because `scoring/scores.json` only has that experiment.
- The scorers correctly handle all 3 experiments and will produce all metrics when passkey_retrieval and downstream_tasks data is available.

**Notes:**
- The split design uses interleaved lengths for length_extrapolation (train: 1k/4k, test: 2k/8k) which probes the extrapolation claim directly.
- Passkey retrieval splits by context length (train: short contexts 1k/1.5k, test: long contexts 4k/8k).
- Downstream tasks split by benchmark rarity (train: common arc/e/c/hellaswag/piqa, test: rare mmlu/sciq/summscreen).
