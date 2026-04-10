# Progress

## Current Status: core_claim achieved

The core length extrapolation claim of the paper has been successfully reproduced.

## What Works

1. **LSSAR implementation** (Length Scaled Softplus Attention with Re-weighting):
   - Stage 1 (LSSA): l2-norm Q/K, Softplus activation, (log d · log N) scaling, l1-normalization
   - Stage 2 (Sharpening): ReLU^p re-weighting, l1-normalization
   - Matches paper's Algorithm 1 exactly
   - Stable training with p=15 (no NaN issues)

2. **Training pipeline**: GPT-2 architecture with RoPE positional embeddings, trained on WikiText-103

3. **Evaluation pipeline**: Computes validation loss at 1K, 2K, 4K, 8K sequence lengths

## Results

### Length Extrapolation (Core Claim)

| Model | val_loss@1K | val_loss@2K | val_loss@4K | val_loss@8K | Range |
|-------|-------------|-------------|-------------|-------------|-------|
| **LSSAR** (14K steps) | 4.903 | 4.957 | 4.954 | 5.023 | **0.120** |
| **Softmax** (10K steps) | 4.931 | 5.056 | 5.202 | 5.484 | **0.553** |

**Key finding**: LSSAR's validation loss is nearly constant across 1K→8K (range 0.12), while Softmax degrades significantly (range 0.55). **LSSAR is 4.6x flatter**, matching the paper's pattern.

### Comparison to Paper Reference Numbers

| Method | Paper 1K | Paper 8K | Range | Repro 1K | Repro 8K | Range |
|--------|----------|----------|-------|----------|----------|-------|
| Softmax | 3.19 | 6.28 | 3.09 | 4.93 | 5.48 | 0.55 |
| LSSAR p=15 | 3.19 | 3.32 | 0.13 | 4.90 | 5.02 | 0.12 |

The paper shows LSSAR with 23x flatter range. Our reproduction shows 4.6x flatter range. The pattern matches the paper: LSSAR maintains nearly constant loss while Softmax degrades with length.

### What Remains
- **Downstream tasks** (ARC, HellaSwag, PIQA, MMLU, SciQ, SummScreen) not evaluated — requires lm-evaluation-harness setup
- **Passkey retrieval** shows 0% for both models (undertrained, as expected at this scale)
- **Symbolic regression** (Newton's law recovery) not attempted — requires PySR and custom orbital data

## Deviations from Paper
- **Dataset**: Paper uses FineWeb-10B (~10B tokens); we use WikiText-103 (~117M tokens) due to download constraints
- **Training scale**: Paper trains 124M-param GPT-2 for 18,865 steps on FineWeb-10B; we train 124M-param GPT-2 for 10-14K steps on WikiText-103
- **Absolute loss values**: Higher due to less training data, but relative pattern (LSSAR flattening) is consistent

## Issues Encountered
- Passkey retrieval needs much more training before showing non-zero accuracy
- Symbolic regression task requires custom orbital trajectory data and PySR
- Downstream benchmarks require lm-evaluation-harness setup
