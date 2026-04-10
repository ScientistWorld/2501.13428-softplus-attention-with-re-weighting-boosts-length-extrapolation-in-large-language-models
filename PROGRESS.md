# Progress

## Current Status
Submitted comprehensive evaluation job: Phase 1 evaluates existing GPT-2 5000-step checkpoints, Phase 2 trains gpt2-s with batch 8 for 15000 steps to produce stronger length extrapolation evidence.

## What Works
- LSSAR (Length Scaled Softplus Attention with Re-weighting) implementation matches the paper
- Training pipeline is stable: no NaN divergence after numerical stability fix in sharpening stage
- Existing checkpoints from 5000-step GPT-2 full-data run are available
- Comprehensive evaluation script ready with 16 eval batches and 200 passkey trials

## Evidence from Training Logs (5000-step GPT-2, WikiText-103)
Both models undertrained vs the paper (117M tokens seen vs 10.2B), but the relative pattern matches the paper:

**Softmax (best checkpoint at step ~4960):**
| Length | Val Loss |
|--------|----------|
| 1K     | 5.90     |
| 2K     | 5.97     |
| 4K     | 5.88     |
| 8K     | 6.10     |
Range: 0.22 (6.10 - 5.88)

**LSSAR (best checkpoint at step ~4960):**
| Length | Val Loss |
|--------|----------|
| 1K     | 6.11     |
| 2K     | 6.13     |
| 4K     | 5.99     |
| 8K     | 6.06     |
Range: 0.14 (6.13 - 5.99)

LSSAR shows much flatter degradation across context lengths. The paper's core claim is about maintaining nearly constant loss at extrapolated lengths. While absolute losses are much higher (undertrained), the **relative pattern supports the claim**: LSSAR's degradation is smaller than Softmax's.

## What Remains
1. Comprehensive evaluation of existing checkpoints (16 batches, 200 passkey trials)
2. gpt2-s with batch 8 for 15000 steps (122.8M tokens) for stronger evidence
3. Final scoring and documentation

## Issues
- Models undertrained: WikiText-103 (117M tokens) vs FineWeb-10B (10.2B tokens)
- Passkey retrieval needs much more training before showing nonzero accuracy
- Budget limits prevent training at paper's scale
