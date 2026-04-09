# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-09 06:35] - method_runs
- Audited the existing workspace against the paper and found the core LSSAR computation was present but the execution pipeline was broken.
- Fixed the training entrypoint so `python -m method.train` resolves the model module correctly.
- Replaced the synthetic-data-first path with a real-text Wikitext-103 download and tokenization pipeline.
- Rewrote job and evaluation scripts to train matched LSSAR and Softmax models on the same data and emit `scoring/scores.json` in the required format.

### [2026-04-09 07:20] - method_runs
- Re-audited the claimed `core_claim` and confirmed it was not justified: no checkpoints or `scoring/scores.json` existed from the previous submission.
- Identified the concrete cluster blocker in `logs/container_build.log`: Docker Hub rate limiting prevented `environment/container.def` from building `ubuntu:22.04`, so the submitted job never reached training.
- Switched the container bootstrap to the already-downloaded local Ubuntu rootfs tar and hardened `environment/setup.sh` so missing `CUDA_HOME` does not crash setup.
- Fixed standalone evaluation drift by making `eval/evaluate_model.py` and the shell wrappers use the same validation-token fallback path and by restoring direct `python eval/evaluate_model.py` imports.
- Verified locally that a one-step CPU run executes the actual LSSAR training path and writes checkpoints on real WikiText-derived tokens.

### [2026-04-09 07:45] - method_runs
- Confirmed that the container build and `setup.sh` now both succeed on the cluster, so the environment packaging is no longer the blocker.
- Determined that the smoke job still exited before training produced checkpoints or `scoring/scores.json`, pointing to a runtime startup issue instead of a build issue.
- Forced compute jobs onto a writable workspace-local Hugging Face cache, enabled explicit offline mode in the container and shell wrappers, and switched evaluation tokenizer loading to `local_files_only=True`.
- Added an offline artifact preflight in `scripts/run.sh` so the next submission will fail with a concrete in-job error if the tokenizer bundle is incomplete.

## Stop Justification
