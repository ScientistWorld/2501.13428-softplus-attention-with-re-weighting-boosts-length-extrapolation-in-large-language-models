# Design Notes - Train/Test Split for 2501.13428

## Iterations Summary

### Iteration 8 (current)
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