# Experiment Overview

## length_extrapolation

Tests useful next-token prediction when input length grows from the 1K training window to 128K. The same targets at each length remove differences in article difficulty from the comparison. Lower loss at every length is rewarded, including training-length quality; beyond the training window, the further the extrapolation, the more a length counts. Stability is not enough if predictions are poor. This experiment has weight 0.6.

## long_range_recall

Tests whether context beyond the training window actually improves predictions on natural text. Inside the same loss windows, it scores only the tokens whose immediately preceding words last appeared more than 1,040 tokens earlier in the window: places where the earlier part of a long article (a name, a phrase, a list entry) is available only beyond the 1K window. Tokens are selected from the input alone, so no method knows which outcomes are scored, and every method is scored on the same tokens. The scored lengths are 2K to 128K, the longest counting most; lower loss is better. This experiment has weight 0.4.

A synthetic copy probe at 1K, 2K and 4K (a held-out passage repeated across distracting text, with the same continuation also scored after the earlier copy is replaced) is reported for context, unscored. Its paired gain at 2K must reach a fixed minimum for a run to count as using distant context at all; predictions late in a very long input must also change materially when its distant first half is replaced. It is not ranked because a verbatim repeat can be solved by a fixed exact-match rule, and a paired gain can be enlarged by predicting worse when nothing repeats.

Both experiments run on independent visible and hidden corpora at the same lengths. Failed or invalid submissions receive the worst value in all metrics of both experiments. No passkey, downstream benchmark, physical-law discovery, speed, or reproduction-agreement score is claimed. Published results for other experiments are retained as metadata in `reference.json`, not ranking targets.
