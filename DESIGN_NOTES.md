# Design Notes — Iteration 6 (Designer Run And Finalization)

## What the real run showed

The split harness completed successfully in job `85b4bc5b-5b2` and wrote both `scoring/scores_train.json` and `scoring/scores_test.json`. Validation passed after the run, including:

1. `eval/train` and `eval/test` independence
2. matching method-key sets across train and test
3. non-identical train/test values
4. primary-metric differentiation on the visible train slice

The finalized split remains a length-based extrapolation benchmark:

- train slice: 1K to 4K probes
- test slice: 2K to 8K probes

## Runtime issue found and fixed before the final run

The prior Stage 2 design exposed `cross_slice_slope_gap` in the visible train slice and defined it as a signed difference. That created two problems:

1. **Leakage**: the visible file included a quantity derived from held-out 2K→8K behavior.
2. **Wrong optimization direction**: a negative signed gap could look artificially good even when its magnitude was larger.

I fixed both before submitting the final scoring job:

- removed `cross_slice_slope_gap` from `eval/train/score_slice.py`
- kept `cross_slice_slope_gap` only in `eval/test/score_slice.py`
- redefined it as an absolute slope mismatch so near-zero is always best
- updated `scoring/reference.json` to match the new meaning

This preserves the anti-shortcut goal while keeping the visible slice clean.

## Final real-run baseline

### Train slice (`scores_train.json`)

- `lssar_p15`: range 0.0512, relative increase 0.0104, slope 0.0171
- `softmax`: range 0.2702, relative increase 0.0548, slope 0.0901

### Test slice (`scores_test.json`)

- `lssar_p15`: range 0.0660, relative increase 0.0133, slope 0.0110, cross-slice gap 0.0061
- `softmax`: range 0.4272, relative increase 0.0845, slope 0.0712, cross-slice gap 0.0189

## Interpretation

The split behaves as intended on the frozen reproduced method:

- the candidate system remains much flatter than the matched baseline on both slices
- the held-out slice is modestly harder, not catastrophically harder
- the hidden slope-gap diagnostic favors the candidate system and would penalize train-only tuning

Using the primary range metric, the test/train ratio is:

- `lssar_p15`: 1.29x
- `softmax`: 1.58x

That gap is large enough to make test distinct, but small enough that the benchmark is still measuring the same scientific quantity.

## Coverage caveat

Only `length_extrapolation` is active in the official gym score. `passkey_retrieval` and `downstream_tasks` still exist in `scoring/reference.json` for paper context, but they do not appear in `scoring/scores.json` and therefore are not part of the competitive benchmark yet.
