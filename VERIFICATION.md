# Verification Report

## Initial Assessment

The workspace started in a mostly usable state at `core_claim`. The scored 45M length-extrapolation comparison was present in `scoring/scores.json`, `python3 validate.py --compare` passed, the evaluation code was independent from `method/`, and the train/test split artifacts were structurally consistent. The remaining problems were in the gym contract itself: one scoring document still leaked method names, and `scoring/reference.json` assigned nonzero benchmark weight to designer-added split diagnostics rather than reserving the public objective for the paper's main scientific quantity.

## Issues Found

- Critical: `scoring/reference.json` gave nonzero coefficients to train/test split diagnostics such as slice-local loss ranges, relative increases, slope diagnostics, and cross-slice gap metrics. Those fields are useful for anti-shortcut inspection, but they should not steer the public benchmark objective.
- Minor: `scoring/TARGETS.md` still contained explicit reproduced method names, which leaked unnecessary solution information into a high-level scientist-facing file.
- Minor: the split artifacts (`scores_train.json` and `scores_test.json`) are post-processed views of `scores.json`, not additional reproduced experiments. That needed to be stated more clearly in the docs so future agents do not over-interpret them.
- Minor: `scripts/download.sh` is self-contained and all URLs resolve, but it still depends on a local parquet-conversion dependency (`pyarrow`) during download. This is a packaging smell, but it does not invalidate the current `core_claim` workspace because the checked-in environment already supports the existing flow.

## Fixes Applied

- Set the coefficients of all designer-added train/test split diagnostics in `scoring/reference.json` to `0.0` and rewrote their descriptions so they are explicitly auxiliary checks rather than part of the public gym objective.
- Tightened `scoring/TARGETS.md` to remove method-name leakage and clarified that the split diagnostics are auxiliary inspection signals, not benchmark-ranking targets.
- Updated `scoring/EXPERIMENTS.md` so it explicitly describes the train/test files as anti-shortcut instrumentation instead of extra reproduced experiments.
- Re-ran `python3 validate.py --compare` after the scoring-contract edits to confirm the workspace still validates cleanly.

## Final Judgment

This workspace is ready to serve as a gym at `core_claim`. Improve-mode agents have a valid scored baseline and reusable evaluation entrypoints. From-scratch-mode agents have a method-agnostic problem statement, method-safe scoring docs, and a public objective centered on the paper's actual length-extrapolation claim rather than on auxiliary diagnostics.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: only the main scaled length-extrapolation setting is officially scored; the auxiliary second-scale result and split diagnostics remain supporting evidence, not additional public benchmark targets.
