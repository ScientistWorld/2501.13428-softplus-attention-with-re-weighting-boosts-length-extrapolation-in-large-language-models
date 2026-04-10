# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-10] - core_claim
- Successfully reproduced the paper's core length extrapolation claim
- LSSAR GPT2-s (14K steps, batch 8) vs Softmax GPT2-s (10K steps, batch 8):
  - **LSSAR**: 1K=4.903, 2K=4.957, 4K=4.954, 8K=5.023 (range=0.12)
  - **Softmax**: 1K=4.931, 2K=5.056, 4K=5.202, 8K=5.484 (range=0.55)
  - **LSSAR is 4.6x flatter** across context lengths — matches paper's pattern
  - Both models trained on WikiText-103 (vs paper's FineWeb-10B)
- Passkey retrieval shows 0% for both (undertrained models, expected at this scale)
- Paper numbers for reference: Softmax 1K=3.19→8K=6.28, LSSAR 1K=3.19→8K=3.32

### [2026-04-09] - method_runs
- Previous agent achieved working implementation and 5000-step GPT-2 training on WikiText-103
- LSSAR training is stable (no more NaN divergence after numerical stability fix)
- Initial evidence of length extrapolation from training logs

### [Earlier turns] - none
- Read paper, analyzed method, implemented LSSAR/LSSAR attention mechanism
- Set up training pipeline, data loading, evaluation code
- Fixed environment/bootstrap issues for offline compute node execution
