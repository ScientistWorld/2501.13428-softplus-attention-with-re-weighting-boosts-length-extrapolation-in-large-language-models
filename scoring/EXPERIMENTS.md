# Experiment Overview

## length_extrapolation

Tests whether a trained autoregressive language model keeps validation loss stable when evaluated at sequence lengths longer than the training length. The key quantity is the loss range from 1K to 8K tokens, with 1K loss retained as a constraint so a method cannot look good by being uniformly poor.

This is the only reproduced experiment included in `scoring/scores.json`. Paper-reported retrieval and downstream results remain in `scoring/reference.json` for context, but they are not part of the reproduced gym score until they are meaningfully reproduced.

The train/test split exposes different extrapolation intervals rather than copy-pasting the full score: `scores_train.json` measures 1K to 4K behavior, while `scores_test.json` measures 2K to 8K behavior. A real improvement should reduce loss growth on both slices. A shortcut that targets only the visible train slice should widen the gap between those two files. These split artifacts are auxiliary anti-shortcut checks, not additional reproduced experiments or public ranking targets.

The visible train slice exposes only train-window quantities. The held-out test slice additionally reports a slope-mismatch diagnostic that compares the visible and hidden windows without leaking that hidden quantity into the train file.

On the current reproduced pair, the candidate system remains flatter than the matched reference baseline on both slices, and the test slice is only modestly worse than train for each method. That is the intended regime for the gym: the held-out slice is distinct enough to catch shortcutting, but not so hard that the reproduction collapses.

An auxiliary second-scale checkpoint comparison is stored in `scoring/scores_124m.json`. It reproduces the flatter long-context loss curve at 124M scale, but it is kept outside the official gym score because the training-length constraint is worse there than in the main 45M comparison.
