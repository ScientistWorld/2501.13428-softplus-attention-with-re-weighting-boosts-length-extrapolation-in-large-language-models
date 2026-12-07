# Evaluation Targets

Both experiments below have entries in `scores.json`, `scores_train.json` and `scores_test.json`.

| Experiment | Benefit | Constraint | Weight |
| --- | --- | --- | ---: |
| length_extrapolation | Lower next-token NLL at 2K, 4K, 8K, 16K, 32K | Lower 1K NLL; fixed useful-prediction ceiling at every length | 0.6 |
| long_range_recall | Lower NLL at 2K, 4K, 8K, 16K, 32K on natural tokens whose context last occurred beyond the 1K window | Copy-probe gain at 2K above a fixed minimum; causal, stateless full-context conditioning | 0.4 |

Training uses 1K contexts; evaluation never fine-tunes. There is no scored absolute loss range, slope, or match to a published target. All six lengths score the same target tokens; the distant-context tokens are a fixed, input-defined subset of them, identical for every method. The synthetic copy-probe metrics (`recall_gain/acc/loss_*`) are diagnostics with coefficient 0. See `briefing/evaluation.md` for the submission interface, trial counts, coefficients and fixed validity thresholds.

Run `bash scripts/evaluate_train.sh` or `bash scripts/evaluate_test.sh`, without arguments. These recompute metrics from every submission on disk, not from claimed numbers. Paper-reported values remain unchanged under `_paper_reported` in `reference.json`; they are on another corpus and training scale and are not reproduction tolerances.
