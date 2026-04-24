# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-24 01:20] - core_claim_plus
- Completed the queued GPT-2-124M eval-only job on the existing LSSAR and Softmax checkpoints.
- The second model scale reproduces the same qualitative length-extrapolation effect: LSSAR loss range is 0.147 versus 0.343 for Softmax from 1K to 8K.
- The 124M result does not preserve the training-length constraint as cleanly as the 45M result, so this supports `core_claim_plus` but not a higher milestone.

### [2026-04-24 01:39] - core_claim
- Audited the inherited workspace against the paper, scoring contract, and completed job artifacts.
- Confirmed the method code is a real LSSAR implementation and the validated 45M reproduction still supports the paper's central length-extrapolation claim.
- Fixed the official score packaging so `scoring/scores.json` now matches the current gym contract by keeping only the reproduced length-extrapolation experiment.

### [2026-04-24 01:18] - method_runs
- Confirmed the repository implements the paper's two-stage LSSAR attention rather than a surrogate.
- Verified the method, training, and checkpoint evaluation code run end-to-end on the scaled WikiText-103 setup.

### [2026-04-24 01:18] - core_claim
- Confirmed the reproduced 45M comparison supports the paper's central length-extrapolation claim.
- LSSAR keeps a much flatter 1K to 8K validation-loss curve than the matched Softmax baseline on the same scaled setup.
- Prepared an eval-only follow-up job for the existing 124M checkpoints to test a second model scale for `core_claim_plus`.
