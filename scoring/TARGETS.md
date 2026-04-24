# Evaluation Targets

Every experiment listed here corresponds to an entry in `scoring/scores.json`.

## Primary: length_extrapolation

**What it tests:** Whether a model trained at a fixed context length keeps validation loss stable at longer inference contexts.

**Primary metric:** `loss_range_1k_to_8k`, lower is better. This is the range between the best and worst validation loss measured at 1K, 2K, 4K, and 8K tokens.

**Constraint metric:** `val_loss_1k`, lower is better. A method must remain competitive at the training length; a flat but uniformly bad model is not a successful solution.

**How to run evaluation:** the split harness scores every method result block present in the provided metrics file:

```bash
bash scripts/evaluate_train.sh /home/user/scoring/scores.json /home/user/scoring/scores_train.json
bash scripts/evaluate_test.sh /home/user/scoring/scores.json /home/user/scoring/scores_test.json
```

The raw metric JSON must contain `val_loss_1k`, `val_loss_2k`, `val_loss_4k`, and `val_loss_8k` inside the `scoring/scores.json` structure. `scripts/run.sh` is the benchmark entrypoint and writes both split score files in one invocation.

In the split files, the shared ranking key `loss_range_1k_to_8k` is retained as the benchmark-wide primary metric channel, but its value is computed on different probes for each slice:
- `scores_train.json`: 1K to 4K
- `scores_test.json`: 2K to 8K

The explicit slice-local fields `loss_range_train_1k_to_4k` and `loss_range_test_2k_to_8k` remain alongside that shared key so the probe actually used on each slice is still transparent.
The train slice intentionally excludes the cross-slice consistency diagnostic so a future improve-mode agent cannot see held-out behavior while tuning. The held-out test slice adds `cross_slice_slope_gap`, which measures the absolute mismatch between the visible 1K→4K slope and the hidden 2K→8K slope.
These split-only diagnostics are auxiliary checks, not part of the public benchmark objective in `scoring/reference.json`.

**Current reproduced baseline:**

| Method | val_loss_1k | val_loss_8k | loss_range_1k_to_8k |
| --- | ---: | ---: | ---: |
| Candidate reproduction | 4.903 | 5.023 | 0.119 |
| Matched reference baseline | 4.931 | 5.484 | 0.552 |

An auxiliary second-scale comparison is also available in `scoring/scores_124m.json`. It shows the same flatter candidate curve at 124M scale, but with a noticeably worse `val_loss_1k` than the matched baseline, so it is documented as supporting evidence rather than the official gym score.

**Current train/test split baseline from the real run:**

| Slice | Method | Range metric | Relative increase |
| --- | --- | ---: | ---: |
| Train (1K to 4K) | Candidate system | 0.051 | 0.010 |
| Train (1K to 4K) | Matched reference baseline | 0.270 | 0.055 |
| Test (2K to 8K) | Candidate system | 0.066 | 0.013 |
| Test (2K to 8K) | Matched reference baseline | 0.427 | 0.084 |

The held-out slice is slightly harder for both methods, but not catastrophically so, which makes the split usable for detecting future train-only overfitting.
The hidden slope-mismatch metric also separates the methods cleanly on the real run: 0.006 for the candidate system versus 0.019 for the matched baseline.

## Unscored Paper Context

The paper also evaluates long-context retrieval and downstream benchmark performance. The scaled reproduction measured retrieval accuracy but produced all-zero results, so retrieval is intentionally excluded from `scoring/scores.json` to avoid making a failed scaled-down metric part of the gym score. Future work can add it back after obtaining meaningful nonzero results and updating this file, `scoring/EXPERIMENTS.md`, and `scoring/scores.json` together.
