# Research Direction

## Research Problem
This paper improves length extrapolation in Large Language Models. The core question is: how can we make transformers maintain performance when processing sequences much longer than they were trained on?

## Core Contribution
The paper's key insight is a two-stage attention mechanism:
1. **LSSA**: Replace Softmax with Softplus + l2-normalized Q/K + (log d · log N) scaling + l1-normalization
2. **Sharpening**: Re-weight via ReLU^p + l1-normalization to sharpen attention peaks

The scientist must work on improving the attention mechanism itself — specifically the normalization stage (LSSA) and/or the sharpening stage.

## Approach Scope
The scientist may explore:
- Different activation functions in place of Softplus (while maintaining l1-normalization)
- Different sharpening strategies (alternative to ReLU^p)
- Different scale factors (the log d · log N component)
- Different power values for the sharpening stage
- Improved training procedures for better extrapolation
- Combining LSSAR with other techniques (RoPE variants, etc.)

## Out of Bounds
- Replacing the two-stage LSSAR attention entirely with a different mechanism (linear attention, SSM, etc.) is out of scope
- Training at sequence lengths significantly longer than 1K tokens (e.g., training at 8K to evaluate at 16K — that's not extrapolation, that's training to the target)
- Positional embedding modifications without also using LSSAR
- Using a model already trained at the target length
