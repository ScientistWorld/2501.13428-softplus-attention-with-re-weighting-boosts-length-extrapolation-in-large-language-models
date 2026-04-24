# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-24 01:18] - method_runs
- Confirmed the repository implements the paper's two-stage LSSAR attention rather than a surrogate.
- Verified the method, training, and checkpoint evaluation code run end-to-end on the scaled WikiText-103 setup.

### [2026-04-24 01:18] - core_claim
- Confirmed the reproduced 45M comparison supports the paper's central length-extrapolation claim.
- LSSAR keeps a much flatter 1K to 8K validation-loss curve than the matched Softmax baseline on the same scaled setup.
- Prepared an eval-only follow-up job for the existing 124M checkpoints to test a second model scale for `core_claim_plus`.
