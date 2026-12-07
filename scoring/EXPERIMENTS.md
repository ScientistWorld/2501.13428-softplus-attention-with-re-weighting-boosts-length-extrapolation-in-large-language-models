# Experiment Overview

## length_extrapolation

Tests useful next-token prediction when input length grows from the 1K training window to 32K. The same targets at each length remove differences in article difficulty from the comparison. Lower loss at every length is rewarded, including training-length quality. Stability is not enough if predictions are poor. This experiment has weight 0.6.

## long_range_recall

Tests whether distant information actually improves predictions. A held-out passage is repeated in distracting natural text; the same continuation is also scored when the earlier occurrence is replaced. The paired difference distinguishes retrieval from predicting a continuation using only nearby words. The scored lengths are 2K, 4K, 8K and 16K. This experiment has weight 0.4. Accuracy and absolute continuation loss provide additional unscored context.

Both experiments run on independent visible and hidden corpora at the same lengths. Failed or invalid submissions receive the worst value in all metrics of both experiments. No passkey, downstream benchmark, physical-law discovery, speed, or reproduction-agreement score is claimed. Published results for other experiments are retained as metadata in `reference.json`, not ranking targets.
