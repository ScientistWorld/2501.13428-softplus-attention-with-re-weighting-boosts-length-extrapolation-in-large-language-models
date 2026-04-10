# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-10 05:00] - core_claim
- Reproduced the core length extrapolation claim of the paper
- LSSAR (p=15) validation loss range across 1K→8K: 0.12 (nearly flat)
- Softmax baseline validation loss range: 0.55 (degrades significantly)
- LSSAR is **4.6x flatter** than Softmax — the key pattern from the paper is reproduced
- Dataset: WikiText-103 (~117M tokens, 1024 seq len, 10-14K training steps)
- Model: GPT-2-small (6 layers, 6 heads, 384 dim, ~45M params) with RoPE
- Passkey retrieval shows 0% for both (expected: smaller model on less data than paper's FineWeb-10B)

### [2026-04-10 04:50] - method_runs
- LSSAR implementation complete and verified: two-stage attention (LSSA + sharpening)
- Training pipeline functional with both LSSAR and Softmax baselines
- Evaluation pipeline computes val_loss at 1K/2K/4K/8K sequence lengths
