# Verification Report

## Initial Assessment

The workspace now supports `core_claim_plus`. The implemented method is the paper's actual two-stage attention algorithm, the matched baseline is present, the reproduced 45M length-extrapolation scores show a substantially flatter 1K-to-8K validation-loss curve for the candidate method than for the baseline, and the later 124M eval-only checkpoint run reproduces the same qualitative effect at a second model scale.

The public gym surface was mostly clean when this verification started. `scoring/scores.json` contained only the meaningfully reproduced `length_extrapolation` experiment, while unreproduced retrieval and downstream results stayed in `scoring/reference.json` as paper context. The method-agnostic files described the long-context language-modeling problem and evaluation without exposing the paper's solution.

## Issues Found

- Minor: `scripts/evaluate.sh` sourced the method runtime bootstrap even though the evaluator only wraps raw metric JSON using the Python standard library. On the login node, this could try to unpack cp310 torch wheels under Python 3.12; it was unnecessary for from-scratch gym scoring.
- Minor: The split-evaluation pass initially left `action.yaml` without a `milestone` field, which caused the system to read the completion state as `none` even though the repository's validated evidence already supported at least `core_claim`.
- Cosmetic: The root contains ignored/system-owned entries such as `.venv`, `torchinductor_user`, `README.md`, and `manifest.json`. Tracked deliverable files remain in the expected directories, and these root entries do not affect the gym.

## Fixes Applied

- Removed the bootstrap dependency from `scripts/evaluate.sh`; it now calls only `eval/evaluate_model.py` and works as a standalone raw-metric scorer.
- Completed and inspected the auxiliary GPT-2-124M eval-only checkpoint comparison, which preserves the core length-extrapolation effect at a second scale even though the training-length constraint is weaker there.
- Ran the split harness through `scripts/run.sh`, writing `scoring/scores_train.json` and `scoring/scores_test.json` for the official gym experiment and confirming that the held-out slice remains distinct but not collapsed.
- Restored the milestone field in `action.yaml` so the workspace state is recorded consistently with the validated evidence.
- Re-ran lightweight checks:
  - `python3 validate.py --compare`
  - `bash -n scripts/run.sh scripts/evaluate.sh scripts/reproduce.sh scripts/method.sh scripts/baseline.sh scripts/download.sh environment/setup.sh environment/container.def`
  - `python3 -m py_compile eval/evaluate_model.py method/checkpoint_eval.py scripts/run_eval.py data/text_dataset.py data/prepare_wikitext.py`
  - `bash scripts/evaluate.sh scoring/scores.json lssar_p15 tmp/final_verify_scores.json`

## Final Judgment

The workspace is ready to serve as a gym at `core_claim_plus`. Improve-mode agents can use the implementation, baseline, checkpoints, and reproduction scripts. From-scratch-mode agents can use the problem definition, data, evaluation wrapper, targets, constraints, and direction documents without being shown the paper's solution path.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled WikiText-103 reproduction only; retrieval and downstream paper claims are documented but not part of the reproduced gym score, and the auxiliary 124M run does not preserve the training-length constraint as cleanly as the 45M comparison.
