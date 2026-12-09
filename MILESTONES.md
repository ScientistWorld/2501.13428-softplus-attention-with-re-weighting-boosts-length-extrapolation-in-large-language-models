# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-24 09:10] - core_claim
- Re-opened the workflow because the strongest supported milestone is still `core_claim` and the previous `done` state would have ended the paper too early.
- Replaced the redundant re-evaluation `run.sh` with a real GPU job that trains matched `softmax`, `lssa`, and `lssar` runs under the current GPT-2-style backbone and writes an auxiliary merged score file.
- Fixed two reproducibility issues while preparing that job: the training scripts now prefer the tracked WikiText-103 tensors that actually exist in the repo, and the `gpt2-xl` preset now matches the standard GPT-2 355M depth.

### [2026-04-24 08:58] - core_claim
- Final gym verification kept the milestone at `core_claim` and confirmed the scored 45M comparison remains the only official reproduced benchmark result.
- Tightened the scoring contract so train/test split diagnostics stay available for anti-shortcut inspection but no longer contribute to the public benchmark objective.
- Re-validated the workspace with `python3 validate.py --compare` after the contract cleanup.

### [2026-04-24 08:55] - core_claim
- Re-read the paper and re-audited the active implementation against the LSSA/LSSAR equations.
- Re-validated the scored artifact with `python3 validate.py --compare` and confirmed the public score still comes from a real checkpoint evaluation.
- Chose to stop at `core_claim` because the 45M reproduction is gym-ready and there is no second completed scored artifact that would honestly justify `core_claim_plus`.

### [2026-04-24 03:10] - core_claim
- Audited the inherited implementation against the paper and found two major fidelity gaps: the model stack used RMSNorm/bias-free projections instead of GPT-2-style LayerNorm with biases, and there was no runnable `lssa` stage-1 ablation.
- Patched the model code to use a more faithful GPT-2-with-RoPE backbone and added an executable `lssa` training/evaluation path.
- Prepared a new GPU job that trains matched `softmax`, `lssa`, and `lssar` runs under the updated architecture to test whether the paper's Table 1 ordering survives the more faithful implementation.

### [2026-04-24 03:35] - core_claim
- Final verification confirmed the workspace is gym-ready at `core_claim`, not `core_claim_plus`.
- The auxiliary 124M comparison remains useful supporting evidence, but the newer LayerNorm/LSSA/LSSAR ablation was only prepared, not completed as a scored artifact, so there is still no validated second reproduced setting for a higher milestone.
- Tightened method-facing scoring docs so from-scratch scientist agents only see the task, metrics, and constraints rather than the reproduced method names.

### [2026-04-24 02:25] - core_claim
- Normalized the repo state to match the evidence-backed milestone.
- Kept the 124M comparison as auxiliary evidence only and downgraded the public milestone from `core_claim_plus` to `core_claim`.
- Updated `scripts/reproduce.sh` so the end-to-end reproduction now routes final scores through `scripts/evaluate.sh` before writing `scoring/scores.json`.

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

### [2026-12-07] - core_claim
- Retained the faithful author-scale 45M algorithm and fixed-step matched training on WikiText-103; exact full-scale paper replication remains unclaimed.
- Finalized real paired prediction and distant-recall scoring, restored the training-length quality metric and removed phantom targets/non-monotone flatness scoring.
- Submitted one combined final hardening check of saved reference/baseline weights, a frozen-weight better-procedure candidate, weaker runs and fixed major shortcuts. Results pending.

### [2026-12-09] - core_claim
- Final hardening, checked in two jobs without retraining:
  - evaluation to 128K with coefficients that grow with the extrapolation factor; brute-force 8K fine-tuning now ranks below the reference (−0.201 raw, previously first);
  - a second, undisclosed 448-token far block, which closes the attention-sinks-plus-window shortcut;
  - material first-half dependence (mean KL ≥ 3e-4), which closes the window-plus-tiny-leak shortcut (+1.150 raw before) on both slices.
- Headroom: a frozen-weight local/global hybrid beats the reference by +1.027 raw (paired 95% [+0.81, +1.25]).
- Left open, stated in HARDENING.md:
  - engineered distant injections above the threshold still outrank the reference;
  - the long-length metric rewards down-weighting distant context, because the reference's loss rises beyond 16K.
- Milestone unchanged.

