# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

## Research Question

Autoregressive language models are usually trained with a fixed context length, but in practice they are often asked to process much longer inputs at inference time. Performance commonly degrades sharply once evaluation sequences exceed the training length: validation loss rises, retrieval of distant information fails, and attention may become dominated by position-dependent artifacts rather than relevant content. The problem is to design a language model that preserves long-context behavior without needing to retrain at the target length.

## Why It Matters

Length extrapolation matters for any deployment where the useful context exceeds the affordable training window, including long documents, multi-turn conversations, and code repositories. If extrapolation fails, the user must either drop context or pay the cost of longer-context training. A solution that preserves behavior beyond the training window makes long-context use cheaper and more practical.

## Success Criteria

A successful solution should:
1. **Maintain stable validation loss** at inference sequence lengths far beyond the training length (e.g., 8K-16K tokens when trained on 1K)
2. **Enable effective retrieval** of specific tokens (passkeys) within long distracting contexts
3. **Achieve competitive or superior performance** on standard downstream benchmarks relative to a matched baseline
4. **Ensure numerical stability** during training and inference
5. **Avoid pathological position bias** so that relevant long-range tokens remain accessible
