# Research Direction

This gym is about improving length extrapolation in autoregressive language models.

## Research Problem

The core question is how to keep a language model useful when it is evaluated on sequences much longer than those seen during training. A successful method should reduce the rise in validation loss at longer contexts while preserving quality at the original training length.

## Allowed Scope

Scientists may explore changes that improve long-context behavior while keeping the benchmark comparable:

- Alternative internal token interaction mechanisms.
- Alternative internal scaling strategies.
- Position handling changes that do not train directly at the target evaluation length.
- Training-stability improvements that use the same training data and budget as the comparison method.
- Data curricula or optimizer changes, if the same total token budget is reported and the comparison remains fair.

## Out Of Bounds

Scientists must not:

- Train at the long evaluation context and claim extrapolation at that same length.
- Evaluate on training data instead of held-out validation data.
- Use a substantially larger model or longer training budget without reporting it as a separate scaling result.
- Change tokenization or preprocessing for only one method in a comparison.
- Optimize directly on the validation loss measurements used for final scoring without giving the same tuning budget to all compared methods.
