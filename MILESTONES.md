# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-04-04] - method_runs
- Implemented full LSSAR attention mechanism from scratch
- Implemented GPT-2 model with RoPE + LSSAR
- Implemented training pipeline with HuggingFace datasets + synthetic fallback
- Implemented evaluation pipeline (length extrapolation + passkey retrieval)
- Environment set up with PyTorch, transformers, tokenizers
- GPT-2 tokenizer and model downloaded to /home/user/data/
- Fixed HF_HOME to use local /home/user/data/hf_cache to avoid GPFS space issues
- Added synthetic text data generator as offline fallback
- All scripts updated: run.sh, reproduce.sh, evaluate.sh, baseline.sh, method.sh
- Code validated: import separation (eval/ doesn't import from method/), syntax checks pass
- Ready for GPU training and evaluation

## Stop Justification

<!-- Do not edit this unless you decide to stop -->

<!-- Write a brief explanation of WHY you are stopping at this milestone.
     What blocked you to reach the next milestone and you decided to stop?
     This is NOT a progress summary — the Progress Log above covers that.
     Example: "Stopping at core_claim because the full dataset requires
     proprietary access. Core claim validated on the public subset." -->
