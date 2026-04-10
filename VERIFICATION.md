# Verification Report

## Initial Assessment

The workspace started at `core_claim`. The claimed milestone was justified for the primary length-extrapolation claim: the implemented paper method runs from checkpoints and the reproduced results show a much flatter 1K-to-8K validation-loss curve than the matched baseline. The workspace still needed cleanup before being safe as a from-scratch gym because scoring and documentation included artifacts from partially reproduced secondary experiments.

## Issues Found

- Critical: `scoring/scores.json` included the retrieval experiment with all-zero results. Because gym scoring uses only experiments present in `scores.json`, this would have made a failed scaled-down retrieval metric part of the competitive score.
- Major: Some from-scratch-facing documentation leaked solution-specific terminology or evaluator assumptions.
- Major: `eval/evaluate_model.py` contained checkpoint loading and model-specific evaluator code. This passed import-separation checks, but it was not clean for from-scratch agents because `eval/` exposed solution details.
- Minor: The workspace root contained tracked scratch logs, quick-test scripts, intermediate score files, trajectory dumps, and a container symlink.
- Minor: `README.md` and `manifest.json` are root-owned system placeholder files in this environment. They cannot be removed locally because the filesystem reports them as busy.

## Fixes Applied

- Removed the unreproduced all-zero retrieval experiment from `scoring/scores.json`; the gym score now covers only the reproduced `length_extrapolation` experiment.
- Added `loss_range_1k_to_8k` as the primary flatness metric in `scoring/reference.json` and `scoring/scores.json`, while retaining `val_loss_1k` as a training-length constraint.
- Rewrote `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to keep from-scratch-facing content method-agnostic.
- Moved checkpoint-specific evaluation to `method/checkpoint_eval.py`; replaced `eval/evaluate_model.py` with a method-agnostic raw-metric-to-score wrapper. Updated `scripts/evaluate.sh`, `scripts/method.sh`, `scripts/baseline.sh`, and `scripts/run_eval.py` accordingly.
- Removed root-level scratch artifacts and old intermediate score outputs from version control. The system placeholder files `README.md` and `manifest.json` were marked `skip-worktree` locally because they cannot be removed in this mounted environment.
- Verified with `python3 validate.py --compare`, Python compilation of the affected evaluator scripts, and a direct scorer smoke test using the existing score file.

## Final Judgment

The workspace is ready to serve as a gym at `core_claim`. Improve-mode agents can use the provided method, baseline, checkpoints, and reproduction scripts. From-scratch-mode agents can use the method-agnostic problem, data, evaluation, targets, constraints, and direction documents without being shown the paper's solution path.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled WikiText-103 reproduction only; retrieval and downstream paper claims are documented but not part of the reproduced gym score.
