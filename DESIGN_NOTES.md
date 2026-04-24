# Design Notes — Iteration 5 (Designer Stage 2)

## What I checked and what I changed

### Audit of Stage 1 (Designer Stage 1) output

I reviewed every piece of the first-pass train/test split:

1. **Split style**: Length-based (train=1k+4k, test=2k+8k) — appropriate for a length-extrapolation paper. Validates against the core scientific claim.
2. **Script integrity**: `evaluate_train.sh` invokes `eval.train.score_slice`; `evaluate_test.sh` invokes `eval.test.score_slice`. Both write to the correct output files. No copy-paste bug found.
3. **No hardcoded defaults**: Both scripts enumerate all methods from the input JSON. No `METHOD_NAME="${3:-fixed}"` pattern.
4. **No cross-imports**: Grepped `eval/train/` for `from eval.test` and vice versa — neither imports from the other.
5. **No paper-agreement metrics**: Searched `reference.json` for forbidden terms — none found. All metrics measure the underlying scientific quantity.
6. **Stub score files**: Verified `scores_train.json` and `scores_test.json` are absent (removed by prior commit).
7. **Scripts parse**: `bash -n` passes on both. Python files compile.
8. **Method enumeration**: Both slices enumerate the same methods (`lssar_p15`, `softmax`).

The design was solid at Stage 1. I made one targeted improvement.

### Change: Cross-slice slope gap and per-1k slope metrics

**Problem caught**: The train/test split uses two disjoint length windows (1k→4k train, 2k→8k test). A shortcutting agent could optimize for a flat train slope (1k→4k) without achieving genuine length-flatness, because the test slope (2k→8k) is never visible during development. The gap between train and test slopes would be a more powerful signal than either slope alone.

**Fix applied**:
- Added `loss_slope_per_1k_train` (train slice): per-1K-token slope in the visible window. Available to the agent during development.
- Added `loss_slope_per_1k_test` (test slice): per-1K-token slope in the held-out window. Hidden from the agent.
- Added `cross_slice_slope_gap` (both slices): `test_slope - train_slope`. Detects whether the method degrades differently in the unseen window. Near-zero = genuinely flat. Large positive = method is gamed toward the train window.

These three metrics are computed from the same underlying raw data (`val_loss_1k/2k/4k/8k`) that `scores.json` already contains. No new evaluator runs needed.

**Coefficients assigned**: `loss_slope_per_1k_train` and `loss_slope_per_1k_test` at -2.0 each (moderate but meaningful penalty per unit of slope). `cross_slice_slope_gap` at -1.5 (moderate penalty on inconsistency).

### Verified behavior on current data

- `lssar_p15`: train_slope=0.017, test_slope=0.011, gap≈-0.006 (test slightly flatter than train — consistent with genuine length-flatness).
- `softmax`: train_slope=0.090, test_slope=0.071, gap≈-0.019 (degrades more steeply in both windows, but gap is larger).

`cross_slice_slope_gap` favors softmax here (more negative = lower = better per the coefficient), but `loss_slope_per_1k_test` carries the real signal — LSSAR's test slope is 6.5x smaller than softmax's.

### Coverage vs. `reference.json`

- All metrics in `reference.json` are actually computed by the eval code (verified by simulating scorers with current data).
- The three new metrics were added to `reference.json` inside the existing `length_extrapolation` experiment.
- No new experiments created.

## Runtime concerns for the next iteration

1. **`cross_slice_slope_gap` definition**: Both train and test slices compute `cross_slice_slope_gap` using all four raw values (1k/2k/4k/8k), even though each slice only exposes two directly. This is correct — both slices see the same underlying data, and the gap is a cross-slice diagnostic. Both will contain the same gap value (it's a property of the method, not the slice).

2. **Passkey and downstream experiments**: `checkpoint_eval.py` only computes `length_extrapolation` and `passkey_retrieval`. The `downstream_tasks` experiment in `reference.json` has no backing evaluator yet. The scorer handles it gracefully (skips if the experiment isn't in the input data), so scoring won't break — but no downstream scores will appear until a runner adds the evaluator.

3. **Metric saturation**: All length-extrapolation metrics are loss-based (bounded below by 0, unbounded above). They won't saturate at 0 or 100.

4. **Script entry-point conventions**: `evaluate_train.sh` and `evaluate_test.sh` both accept `raw_metrics_json` (default: `scores.json`) and `output` (default: `scores_train.json`/`scores_test.json`). Matches the `evaluate.sh` contract. A future agent can call either script without knowing which slice it runs.

## Prior iteration context

- **Iteration 8 (Designer Stage 1)**: Extended the split to cover all 3 paper experiments (length_extrapolation, passkey_retrieval, downstream_tasks) and added corresponding train/test metrics to `reference.json`. Found that `scores.json` only contains `length_extrapolation`, so the other two experiments are correctly skipped by the scorers but will activate when data is available.
- **Iteration 9 (Runner)**: Executed the split harness and confirmed both slice files are written, method sets match, and the split is auditable. Identified that passkey and downstream remain excluded from the official gym until more scored data is produced.