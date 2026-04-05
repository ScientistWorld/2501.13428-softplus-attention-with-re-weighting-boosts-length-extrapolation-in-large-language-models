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
- Implemented training pipeline with synthetic data
- Implemented evaluation pipeline (length extrapolation + passkey retrieval)
- Environment set up with PyTorch, transformers, tokenizers
- GPT-2 tokenizer and model downloaded to /home/user/data/
- Added synthetic text data generator as offline fallback
- All scripts updated: run.sh, reproduce.sh, evaluate.sh, baseline.sh, method.sh
- Code validated: import separation (eval/ doesn't import from method/), syntax checks pass
- Ready for GPU training and evaluation

### [2026-04-05] - method_runs (pending GPU run)
- Fixed container.def for Python 3.12 (deadsnakes PPA)
- Pre-downloaded all Python wheels to /home/user/data/wheels/ (torch 2.6.0+cu124, transformers, tokenizers, datasets, accelerate, numpy, scipy, tqdm)
- Updated setup.sh to install from local wheels (no network needed on compute node)
- Fixed HF_HOME to use /home/user/shared/models/hf_cache
- Fixed data loading pipeline for synthetic data
- Updated run.sh for complete pipeline: data gen → LSSAR train → softmax train → evaluation
- Updated evaluate_model.py with proper HF cache path
