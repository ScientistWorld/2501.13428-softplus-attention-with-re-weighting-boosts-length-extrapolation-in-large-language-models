# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py`
- [x] `scoring/scores.json` — reproduced length_extrapolation numbers
- [x] `scoring/TARGETS.md` — primary, constraint, and exploratory targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist
- [x] `scoring/EXPERIMENTS.md` — experiment descriptions

## Code
- [x] Evaluation code in `eval/evaluate_model.py`
- [x] Method implementation in `method/lssar_attention.py`, `method/gpt_lssar.py`, `method/train.py`
- [x] Executable `lssa` ablation path added alongside `lssar` and `softmax`

## Scripts
- [x] `scripts/evaluate.sh` — self-contained evaluation
- [x] `scripts/reproduce.sh` — end-to-end reproduction
- [x] `scripts/download.sh` — data/tokenizer download (idempotent)
- [x] `scripts/baseline.sh` — Softmax baseline training
- [x] `scripts/method.sh` — LSSAR training
- [x] `scripts/run.sh` — job submission script
- [x] `scripts/run_eval.py` — combined evaluation runner

## Environment
- [x] `environment/container.def` — Apptainer container definition
- [x] `environment/setup.sh` — offline wheel verification
- [x] `scripts/bootstrap_python.sh` — runtime Python bootstrap

## Data
- [x] GPT-2 tokenizer in `data/tokenizer/`
- [x] WikiText-103 tokenized corpus in `data/wikitext-103/`
- [x] Wheel files in `data/wheels/` for offline installation

## Milestones
- [x] `method_runs` — LSSAR code executes end-to-end without errors
- [x] `core_claim` — Length extrapolation reproduced (LSSAR 0.12 range vs Softmax 0.55 range at 1K→8K)
- [ ] `core_claim_plus` — Auxiliary GPT-2-124M scaled evaluation completed and also shows a flatter long-context loss curve
