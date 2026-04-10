# Research Direction

These files define the research direction a scientist must follow when working within this environment.

## Research Problem
This paper improves length extrapolation in Large Language Models. The core question is: how can transformers maintain performance when processing sequences much longer than they were trained on? Specifically, how can we prevent attention scores from becoming smooth and uniform as sequence length increases, which causes validation loss to degrade and relevant tokens to become inaccessible?

## Core Contribution
The paper's key insight is that the standard Softmax attention has two deficiencies: (1) numerical instability from the exp() function and attention smoothing as length grows, and (2) inability to maintain focused peaks. The paper addresses both with a two-stage attention:

1. **LSSA (Stage 1 — Normalization)**: Replace Softmax with Softplus + l2-normalized Q/K (cosine similarity) + (log d · log N) dynamic scale factor + l1-normalization. This is numerically stable and provides better length awareness.
2. **Sharpening (Stage 2 — Re-weighting)**: Apply ReLU^p power sharpening with a per-row offset matrix, followed by another l1-normalization. This sharpens attention peaks so the model focuses on relevant tokens even at long contexts.

## Approach Scope
The scientist may explore improvements within the two-stage attention framework:
- Different activation functions replacing Softplus (must maintain non-zero gradients for all inputs and combine with l1-normalization)
- Different sharpening strategies replacing ReLU^p (must amplify strong attention scores relative to weak ones)
- Different scale factors replacing log d · log N (must adapt to sequence length in an entropy-preserving way)
- Different power values p for the sharpening stage (higher = sharper, p=15 was optimal in the paper)
- Training procedure improvements for better extrapolation (learning rate schedules, initialization, data curriculum)
- Combining LSSAR with complementary techniques (RoPE variants, KV cache strategies, etc.)

## Out of Bounds
The scientist must NOT:
- Replace the two-stage LSSAR attention entirely with a fundamentally different mechanism (linear attention, state space models, recurrent architectures) — the contribution is the attention mechanism design, not replacing it
- Train at sequence lengths significantly longer than 1K tokens and claim length extrapolation (training at 8K to evaluate at 16K is not extrapolation)
- Make positional embedding changes without also using LSSAR — positional encoding alone is not the contribution
- Fine-tune at longer sequence lengths to evaluate extrapolation — must use the same model weights trained at 1K
