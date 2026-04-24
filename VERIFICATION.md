# Verification Report

## Initial Assessment

The workspace was broadly healthy: the reproduced `length_extrapolation` result was present in `scoring/scores.json`, `validate.py` passed, train/test split artifacts were consistent, and committed code no longer referenced `shared/`. The claimed `core_claim_plus` milestone was not justified by the artifacts, however. The repository contained an auxiliary 124M comparison, but the newer faithful-ablation follow-up had only been prepared in code and notes, not completed as a scored result.

## Issues Found

- Critical: `core_claim_plus` was not evidence-backed. There was no completed scored artifact for the prepared LayerNorm/LSSA/LSSAR ablation run, so the workspace still had only one validated reproduced setting in the official gym-facing outputs.
- Minor: `scoring/EXPERIMENTS.md` and part of `scoring/TARGETS.md` named the reproduced methods directly, which leaked unnecessary solution detail into files intended to stay method-safe for from-scratch scientists.

## Fixes Applied

- Kept the verified milestone at `core_claim` and updated the tracking documents to explain why the higher milestone is not yet defensible.
- Rewrote the method-name references in `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` to use method-safe labels such as "candidate system" and "matched reference baseline".
- Verified that `scripts/evaluate.sh` works standalone and that every external URL in `scripts/download.sh` resolves successfully with `curl -I -L`.

## Final Judgment

This workspace is ready to serve as a gym at `core_claim`. Improve-mode agents have a valid reproduced baseline, reusable evaluation scripts, and a documented constraint/target structure. From-scratch-mode agents get a clean enough problem definition and method-safe scoring documents after the doc cleanup.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: only the main scaled length-extrapolation setting is officially scored; the second setting remains auxiliary evidence rather than a validated public benchmark.
