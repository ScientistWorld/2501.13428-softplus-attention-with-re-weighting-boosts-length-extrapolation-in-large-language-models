# Experiment Overview

## length_extrapolation

Tests whether a trained autoregressive language model keeps validation loss stable when evaluated at sequence lengths longer than the training length. The key quantity is the loss range from 1K to 8K tokens, with 1K loss retained as a constraint so a method cannot look good by being uniformly poor.

This is the only reproduced experiment included in `scoring/scores.json`. Paper-reported retrieval and downstream results remain in `scoring/reference.json` for context, but they are not part of the reproduced gym score until they are meaningfully reproduced.

An auxiliary second-scale checkpoint comparison is stored in `scoring/scores_124m.json`. It reproduces the flatter long-context loss curve at 124M scale, but it is kept outside the official gym score because the training-length constraint is worse there than in the main 45M comparison.
