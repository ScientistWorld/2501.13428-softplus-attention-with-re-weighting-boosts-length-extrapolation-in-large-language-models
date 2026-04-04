# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

## Research Question

Standard self-attention in Large Language Models uses the Softmax function to compute attention weights. As sequence length increases during inference (beyond the training length), attention scores become smoother and lack distinct peaks — a phenomenon called "attention smoothing." This severely degrades the model's ability to focus on relevant tokens, effectively crippling length extrapolation: the model performs well at its training sequence length but catastrophically fails on longer sequences. Additionally, standard attention suffers from numerical instability due to the exponential function, and exhibits the "attention sink" phenomenon where a few initial tokens attract disproportionate attention regardless of semantic relevance.

## Why It Matters

Length extrapolation is crucial for real-world LLM deployment: models trained on fixed-length sequences (e.g., 1024 tokens) need to process longer documents, conversations, or codebases at inference time. Failure to extrapolate means either truncating context (losing information) or retraining on longer sequences (expensive). A model that can extrapolate beyond its training length would be dramatically more efficient and capable.

## Success Criteria

A successful solution should:
1. **Maintain stable validation loss** at inference sequence lengths far beyond the training length (e.g., 8K-16K tokens when trained on 1K)
2. **Enable effective retrieval** of specific tokens (passkeys) within long distracting contexts
3. **Achieve competitive or superior performance** on standard benchmarks compared to standard Softmax attention
4. **Ensure numerical stability** during training and inference
5. **Mitigate attention sink** — attention should be distributed based on semantic relevance, not just position
