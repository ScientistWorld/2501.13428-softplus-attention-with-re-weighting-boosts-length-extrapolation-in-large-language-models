# Problem Definition

## Research Question

Autoregressive language models are usually trained with a fixed context length, but users often ask them to process longer inputs at inference time. Performance can degrade sharply once evaluation sequences exceed the training length: validation loss rises, retrieval of distant information fails, and the model may over-focus on position-dependent artifacts instead of relevant content.

The problem is to design a language model or modeling method that preserves useful behavior at inference contexts longer than those seen during training, without relying on additional long-context fine-tuning at the target evaluation length.

## Why It Matters

Length extrapolation matters wherever useful context exceeds the affordable training window, including long documents, multi-turn conversations, and code repositories. If extrapolation fails, a system must either drop context or pay the cost of training directly at longer lengths. A solution that preserves behavior beyond the training window makes long-context use cheaper and more practical.

## Success Criteria

A successful solution should:

1. Maintain stable validation loss at inference sequence lengths far beyond the training length, such as 8K tokens after training at 1K tokens.
2. Preserve competitive validation loss at the original training length, so extrapolation is not achieved by making the model uniformly worse.
3. Retrieve specific information from long distracting contexts better than a matched reference baseline.
4. Remain numerically stable during training and inference.
5. Avoid pathological position bias so relevant long-range tokens remain accessible.

The packaged gym tests prediction through 128K (128 times the 1K training length), overall and on the natural tokens whose earlier context lies beyond the training window, with the longest lengths counting most. It preserves short-context prediction as a scored constraint. It uses real held-out English articles rather than a synthetic generating rule; a synthetic copy probe only checks that distant context is used at all. See `evaluation.md` for the fixed task and interface; paper benchmarks not implemented here are not ranking targets.
