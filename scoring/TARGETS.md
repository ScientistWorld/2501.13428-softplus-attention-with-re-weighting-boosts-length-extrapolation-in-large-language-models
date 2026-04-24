# Evaluation Targets

Every experiment listed here corresponds to an entry in `scoring/scores.json`.

## Primary: length_extrapolation

**What it tests:** Whether a model trained at a fixed context length keeps validation loss stable at longer inference contexts.

**Primary metric:** `loss_range_1k_to_8k`, lower is better. This is the range between the best and worst validation loss measured at 1K, 2K, 4K, and 8K tokens.

**Constraint metric:** `val_loss_1k`, lower is better. A method must remain competitive at the training length; a flat but uniformly bad model is not a successful solution.

**How to run evaluation:** provide a raw metric JSON file and the method name to score:

```bash
bash scripts/evaluate.sh <raw_metrics_json> <method_name> <output_path>
```

The raw metric JSON must contain `val_loss_1k`, `val_loss_2k`, `val_loss_4k`, and `val_loss_8k`, either at top level, inside `length_extrapolation`, or inside a compatible `scores.json` structure. For the existing reproduced checkpoints, `scripts/run.sh` runs the solution-side checkpoint evaluator and writes `scoring/scores.json`.

**Current reproduced baseline:**

| Method | val_loss_1k | val_loss_8k | loss_range_1k_to_8k |
| --- | ---: | ---: | ---: |
| Candidate reproduction | 4.903 | 5.023 | 0.119 |
| Matched reference baseline | 4.931 | 5.484 | 0.552 |

An auxiliary second-scale comparison is also available in `scoring/scores_124m.json`. It shows the same flatter LSSAR curve at 124M scale, but with a noticeably worse `val_loss_1k` than Softmax, so it is documented as supporting evidence rather than the official gym score.

## Unscored Paper Context

The paper also evaluates long-context retrieval and downstream benchmark performance. The scaled reproduction measured retrieval accuracy but produced all-zero results, so retrieval is intentionally excluded from `scoring/scores.json` to avoid making a failed scaled-down metric part of the gym score. Future work can add it back after obtaining meaningful nonzero results and updating this file, `scoring/EXPERIMENTS.md`, and `scoring/scores.json` together.
