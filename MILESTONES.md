# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-09 13:35] - method_runs
- Reviewed completed job `fa7366d3-058`, which finished the `eval_only` pass for the matched `5000`-step GPT-2 full-data regime and wrote `scoring/scores_fullwt103_steps5000.json`.
- The scored comparison confirms that LSSAR is still worse than softmax at `1k`, `2k`, and `4k`, with only a slight advantage at `8k`, while passkey retrieval remains `0.0` for both models.
- Stopping at `method_runs`: the implementation is real and reusable, but the current accessible scale does not support the paper's core claim, and pushing closer to the paper's original data/training budget would exceed the remaining practical budget for this workspace.

### [2026-04-09 13:29] - method_runs
- Reviewed completed job `2c2f6abc-4cc`, which finished the staged `5000`-step GPT-2 full-data softmax branch and wrote both `softmax_best.pt` and `softmax_results.json`.
- The strongest new baseline artifact reports `final_val_loss=5.9664`, with extrapolation losses `5.9835 / 5.8330 / 5.9290 / 6.1294` at `1k / 2k / 4k / 8k`.
- This still does not justify `core_claim`: the raw matched `5000`-step comparison still favors softmax at `1k`, `2k`, and `4k`, so the next submission is narrowed to `eval_only` to write the formal scored comparison for this regime.

### [2026-04-09 13:08] - method_runs
- Reviewed completed job `9815802a-b39`, which finally finished the staged `5000`-step GPT-2 full-data LSSAR branch and wrote both `lssar_step5000.pt` and `lssar_results.json`.
- The strongest new method artifact now reports `final_val_loss=6.1558`, with extrapolation losses `6.1690 / 5.9880 / 6.0286 / 6.0972` at `1k / 2k / 4k / 8k`.
- This still does not justify `core_claim` because the matching `5000`-step softmax baseline and final scored comparison do not exist yet, so `scripts/run.sh` is now retargeted to `softmax_only` for the next normal-queue submission.

### [2026-04-09 12:43] - method_runs
- Reviewed completed job `3386b1d5-b8b`, which confirms the staged `lssar_only` path now runs correctly on the cluster and resumes from `lssar_step1600.pt`.
- The run was killed with exit code `-9` again, but it materially advanced the longest real LSSAR training trace in the workspace to at least `step=2080`, with a new validation point at `step=1920 val_loss=6.5090`.
- Updated `scripts/run.sh` so the next continuation saves optimizer-bearing step checkpoints every `320` steps instead of every `800`, reducing the chance that repeated scheduler kills discard several hundred steps of progress.

### [2026-04-09 12:33] - method_runs
- Reviewed completed job `7e171040-0d9`, which exited with code `2` before producing any new `steps5000` artifacts or rolling the workspace logs forward.
- Reproduced the wrapper failure locally: under `set -euo pipefail`, the staged `lssar_only` script still evaluated `ls ... | head -1` for the empty softmax checkpoint directory, and that empty match is enough to terminate the whole job.
- Patched `scripts/run.sh` so checkpoint discovery is nullglob-safe, resume lookup no longer depends on failing `ls` command substitutions, and evaluation-only checkpoint resolution now runs only in `full` or `eval_only` modes.

### [2026-04-09 13:18] - method_runs
- Reviewed completed job `e61cb012-d5a`, which was killed with exit code `-9` again but successfully resumed the `5000`-step GPT-2 full-data LSSAR stage from the prior partial checkpoint.
- The run materially advanced the longest real LSSAR training trace in the workspace: `logs/lssar_train_fullwt103_steps5000.log` now reaches at least `step=1736`, with a recorded validation point at `step=1680 val_loss=6.4326`.
- The checkpoint directory now contains optimizer-bearing resumable checkpoints at `step800`, `step1200`, and `step1600`, so the next continuation no longer needs to fall back to a model-only resume.
- Updated `scripts/run.sh` and `method/train.py` so the next job resumes from the latest `*_step*.pt`, keeps only the newest step checkpoint on disk, and lowers eval/checkpoint frequency to reduce checkpoint churn.

### [2026-04-09 13:05] - method_runs
- Reviewed completed job `598c9340-788`, which was killed with exit code `-9` during the `5000`-step GPT-2 full-data LSSAR stage before the softmax or evaluation stages started.
- The run still produced partial evidence: `logs/lssar_train_fullwt103_steps5000.log` reaches at least `step=560`, and `checkpoints/lssar_gpt2_p15_fullwt103_steps5000/lssar_best.pt` exists, so the longer training attempt does not need to restart from scratch.
- Updated `method/train.py` and `scripts/run.sh` so long runs are now staged and resumable: model-only best checkpoints can resume with the correct LR schedule, and the next submission defaults to `RUN_MODE=lssar_only` with optimizer-bearing periodic step checkpoints enabled.

### [2026-04-09 12:47] - method_runs
- Reviewed completed job `d2a35cdc-6d9`, which is the first normal-queue `3000`-step GPT-2 full-data scored comparison with tagged logs, checkpoints, and score files.
- The result is still honestly below `core_claim`: LSSAR remains worse than the trained softmax baseline at `1k`, `2k`, and `4k`, while only nearly matching it at `8k`, and passkey retrieval remains `0.0` for both models.
- Updated `scripts/run.sh` to make the next submission a `5000`-step GPT-2 full-corpus comparison with slightly reduced eval frequency so the remaining budget goes into training rather than extra evaluation overhead.

### [2026-04-09 12:31] - method_runs
- Reviewed completed job `bdc3cdd1-616`, which exited with `-9` before producing any new `steps3000` checkpoints, scores, or run-tagged logs in the workspace.
- Because no new artifacts were written, the latest trustworthy evidence remains the prior stable `1500`-step GPT-2 full-data comparison, which is still below `core_claim`.
- Updated `scripts/run.sh` to emit run-tagged train/eval logs keyed by `RUN_TAG`, then queue the same `3000`-step GPT-2 full-corpus comparison on a normal job instead of the 1-hour test queue.

### [2026-04-09 12:18] - method_runs
- Reviewed completed job `5222d0a4-6ba`, which is the first stable GPT-2-scale full-data scored comparison after the numerical-stability patch.
- The method-side stability issue is fixed: LSSAR now trains through all `1500` steps without `nan`s and produces a clean best checkpoint plus tagged score files.
- The result is still below `core_claim`: LSSAR remains worse than the softmax baseline at every measured extrapolation length, and passkey retrieval is still `0.0` for both methods.
- Updated `scripts/run.sh` to spend the next submission on a longer `3000`-step GPT-2 full-corpus comparison and to delete stale step/final checkpoint artifacts before training so the next result is easier to audit.

### [2026-04-09 10:59] - method_runs
- Reviewed completed job `beba2b0b-d0f`, which is the first honest GPT-2-scale full-data scored comparison in the workspace.
- The result is still below `core_claim`: the best LSSAR checkpoint is worse than the softmax baseline at every measured extrapolation length, and both models remain at `0.0` passkey retrieval accuracy.
- Identified the concrete method-side blocker from `logs/lssar_train.log`: LSSAR training becomes `nan` around step 179 even though softmax remains stable through the full 1500-step run.
- Patched `method/lssar_attention.py` so the paper's `ReLU(A * N - O)^p` sharpening stage is computed in a numerically stable float32/log-space form before rowwise `l1` normalization, then queued the same GPT-2 full-data comparison as the next validation run.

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

### [2026-04-09 08:05] - method_runs
- Inspected the failed smoke submission and identified the concrete runtime error from `/home/user/jobs/71ee046e-562/result.json`: `ModuleNotFoundError: No module named 'torch'`.
- Traced the failure to `environment/setup.sh` installing packages into `/home/user/.local`, which is hidden on compute nodes because `/home/user` is bind-mounted to the workspace at runtime.
- Switched the environment setup to `uv pip install --system`, removed the stale `.local` exports from the container and job wrappers, and kept the run configured as a 1-GPU smoke test until a real `scoring/scores.json` is produced.

### [2026-04-09 08:29] - method_runs
- Re-audited the workspace after the package-path fix and confirmed the implementation is still the paper's actual two-stage LSSAR attention rather than a surrogate.
- Confirmed that `eval/evaluate_model.py` remains independent of `method/` and that no scored outputs or checkpoints exist yet, so `core_claim` still cannot be restored honestly.
- Ran a fresh one-step local CPU sanity check on the smoke token tensors after the environment changes; training completed and emitted a checkpoint plus JSON metrics, which is enough to justify resubmitting the repaired cluster smoke run.

### [2026-04-09 08:46] - method_runs
- The repaired smoke run still did not submit because environment setup failed before job launch: `uv pip install --system` attempted to write into `/usr/local/lib/python3.10/dist-packages`, which is not writable in the overlay.
- Redirected Python package installation in `environment/setup.sh` to `/root/.local/lib/python3.10/site-packages` and exported that path from `environment/container.def`, avoiding both the hidden `/home/user` bind mount and the unwritable system site-packages path.
- Kept the submission target at the same 1-GPU smoke job so the next environment retry isolates the packaging fix before any milestone claim changes.

### [2026-04-09 09:02] - method_runs
- Reviewed completed job `d7efbcb0-5bc` and confirmed the environment setup now succeeds, but the runtime still exits in the first preflight block with `ModuleNotFoundError: No module named 'torch'`.
- Hardened every shell entrypoint to export `/root/.local/lib/python3.10/site-packages` explicitly at runtime instead of depending on Apptainer `%environment` under `--cleanenv`.
- Added extra job-side diagnostics in `scripts/run.sh` to print `sys.executable` and the leading `sys.path` entries before importing `torch`, so the next retry will show the exact runtime path state if another import failure remains.

### [2026-04-09 09:15] - method_runs
- Reviewed completed job `6fc9311e-a1a` and confirmed the wrapper-side runtime export is working: the compute log shows `/root/.local/lib/python3.10/site-packages` on `sys.path` before the first `import torch`.
- The failure therefore moved from "wrong runtime path" to "wrong persisted install target": `torch` is still absent at runtime even when Python searches that directory.
- Retargeted the environment installation path from `/root/.local/...` to `/opt/researchgym/python/site-packages`, updated all shell wrappers to use the same location, and extended the preflight block to print whether that directory exists before importing `torch`.

### [2026-04-09 09:23] - method_runs
- The next environment rebuild did not reach job submission because `setup.sh` could not create `/opt/researchgym/python/site-packages/nvidia`; that path is not writable in the setup overlay.
- Moved the Python package target again, this time into the mounted workspace at `/home/user/environment/python/site-packages`, which avoids both the hidden overlay-only `/home/user/.local` path and the unwritable `/opt` path.
- Updated the container environment exports and every shell wrapper to use the workspace-local package directory for the next smoke retry.

### [2026-04-09 09:40] - method_runs
- Reviewed completed job `c9f1c610-11a` and confirmed the compute runtime can now see the workspace-local `PYTHONPATH`, but the target directory itself still does not exist on the node, so setup-time installs are not persisting there either.
- Reworked `environment/setup.sh` into a wheelhouse verifier instead of a package installer, eliminating the environment-build failure mode caused by trying to persist Python packages during setup.
- Added `scripts/bootstrap_python.sh` and wired every runtime entrypoint to unpack the predownloaded offline wheels into `/home/user/environment/python/site-packages` before importing `torch` or any other Python dependency.

### [2026-04-09 09:47] - method_runs
- The following environment build still failed before job submission because `setup.sh` expected `/home/user/data/wheels` to exist during setup, but that path is not guaranteed until the runtime workspace bind mount is active.
- Relaxed `environment/setup.sh` so a missing wheelhouse during setup is informational rather than fatal.
- Kept the real dependency path unchanged: the submitted job will still bootstrap packages from the workspace-local wheelhouse at runtime before training starts.

### [2026-04-09 10:02] - method_runs
- Reviewed completed job `2fb1cbe1-776` and confirmed that the offline runtime bootstrap finally executes on the compute node.
- The new failure is deeper in the stack and therefore useful: `torch` now imports from the unpacked wheel tree but aborts while loading CUDA shared libraries because the wheelhouse lacked the required cu124 `nvidia-*` dependency wheels.
- Downloaded the missing CUDA dependency wheels into `data/wheels`, updated `scripts/bootstrap_python.sh` to unpack them, and switched all wrappers to `source` that script so its `LD_LIBRARY_PATH` exports persist into the training and evaluation processes.

### [2026-04-09 10:14] - method_runs
- Refined the runtime bootstrap further after inspecting the local torch wheel layout: raw extraction is not a valid installation method for this wheel because it leaves the `torch/_C` stub tree in an import-broken state.
- Replaced the extraction step in `scripts/bootstrap_python.sh` with an offline `pip install --target` from the local wheelhouse, while keeping the cu124 `nvidia-*` wheels in the dependency set and the CUDA library directories on `LD_LIBRARY_PATH`.
- Skipped using the login-node import result as a blocker because that node runs Python 3.12, whereas the compute container and wheelhouse are pinned to Python 3.10.

### [2026-04-09 10:23] - method_runs
- Reviewed completed job `caeedeb2-cdc` and confirmed that the runtime bootstrap now reaches the installer invocation on the compute node.
- The next concrete blocker is environment-local rather than method-local: `/usr/bin/python3` exists, but `pip` is absent inside the runtime container.
- Updated `scripts/bootstrap_python.sh` to provision `pip` with `python3 -m ensurepip --upgrade` when needed, while keeping `uv` as a secondary fallback if `ensurepip` is unavailable.

### [2026-04-09 10:31] - method_runs
- Reviewed completed job `a0a97a0a-032` and confirmed that the runtime container exposes neither `pip`, nor `ensurepip`, nor `uv`, so installer-based offline bootstrap cannot work there.
- Reverted `scripts/bootstrap_python.sh` to a pure Python wheel-extraction path that is independent of runtime installer availability.
- Added a torch-specific cleanup step that removes the extracted `torch/_C/` stub package after extraction so the compiled `torch/_C*.so` extension can import correctly on the compute node.

### [2026-04-09 10:35] - method_runs
- Reviewed completed job `8d675594-992` and confirmed the compute node now enters the pure-Python wheel extraction path.
- The failure is a narrow shell/runtime propagation bug: the inline Python extraction block could not see `WHEELHOUSE` because the shell variables were assigned but not exported.
- Exported `PYTHON_TARGET`, `PYTHON_BIN_DIR`, `WHEELHOUSE`, and `MARKER` in `scripts/bootstrap_python.sh` so the next retry can continue past the extraction setup.

### [2026-04-09 10:39] - method_runs
- Reviewed completed job `1b5f39c3-8df` and confirmed the runtime bootstrap now reaches the package-tree reset step on the compute node.
- The next failure is not a dependency or import issue: shell `rm -rf` returned `Directory not empty` while clearing the persisted `/home/user/environment/python/site-packages` tree between runs.
- Moved that reset into the inline Python block with `shutil.rmtree(..., ignore_errors=True)` followed by `mkdir`, which is more robust on the workspace filesystem used by repeated jobs.

### [2026-04-09 10:46] - method_runs
- Reviewed completed job `1f7de60d-541` and confirmed the first full cluster execution of the paper method: runtime bootstrap succeeded, offline artifacts loaded, and the LSSAR training run completed all 120 GPU steps with validation losses written to stdout.
- This strengthens `method_runs` with compute evidence from the actual algorithm rather than only local smoke tests.
- The remaining failure is now isolated to the softmax baseline path: `RoPE(...)` was being instantiated inside `RoPEGPTSoftmax.forward()`, leaving the RoPE buffer on CPU and causing a CUDA/CPU mismatch during `apply_rotary`.

### [2026-04-09 10:53] - method_runs
- Reviewed completed job `3d2d2b01-3de` and found that the scheduler-reported success was not yet a useful reproduction result: the job emitted only the Hive wrapper header and produced no new checkpoints or score files.
- Root cause is a wrapper bug, not a modeling bug. `scripts/run.sh` sources `scripts/bootstrap_python.sh`, and the bootstrap script used `exit 0` when the dependency tree was already present, which terminated the parent job script before training or evaluation could run.
- Replaced that warm-start exit with a sourced-script-safe helper so the next retry can continue from bootstrap into baseline training and scoring.

### [2026-04-09 10:59] - method_runs
- Reviewed completed job `05dcfb69-ed7` and confirmed the first fully scored run in this workspace: the job trained LSSAR, trained the softmax baseline, and wrote `scoring/scores.json`.
- This is still not `core_claim`. In the current 120-step smoke regime, LSSAR produced real length-extrapolation metrics but did not outperform the trained softmax baseline, and passkey retrieval stayed at zero across the tested lengths.
- Fixed the remaining evaluator drift by adding the softmax attention RoPE buffer to `eval/evaluate_model.py`, so the next run can score the softmax checkpoint cleanly.
- Upgraded the next comparison run from a 120-step smoke test to an 800-step controlled comparison to test whether the paper's claimed extrapolation benefit appears once both models are less undertrained.

### [2026-04-09 11:08] - method_runs
- Re-checked the completed scored artifacts and confirmed the current evidence is still honest but below `core_claim`: `scoring/scores.json` contains only the weak 120-step LSSAR result, while the trained softmax baseline logged lower validation loss at every tested length.
- Hardened `scripts/run.sh` so each submitted comparison now archives `scores_${RUN_TAG}.json`, `scores_lssar_${RUN_TAG}.json`, and `scores_softmax_${RUN_TAG}.json` instead of overwriting the previous smoke evidence.
- Kept the next action as the longer 800-step controlled comparison, which is the minimum useful follow-up needed to test whether the real LSSAR advantage emerges outside the undertrained smoke regime.

### [2026-04-09 11:20] - method_runs
- Reviewed completed job `2a97f7f4-607`, which ran the longer 800-step comparison cleanly and produced tagged score files for both methods.
- The result is still honestly below `core_claim`: on the smoke-token subset, LSSAR remained worse than softmax on every reported length-extrapolation loss, and both methods stayed at `0.0` passkey retrieval accuracy.
- Updated `scripts/run.sh` so the next submission is explicitly a fuller regime: default `MAX_STEPS` is now `2000`, default passkey trials are `100`, and the run tag records whether the job used the smoke subset or the full WikiText-103 tokenization.

### [2026-04-09 11:28] - method_runs
- Confirmed that the raw full WikiText-103 text is already present locally (`wiki.train.raw`, `wiki.valid.raw`, `wiki.test.raw`), so the remaining gap is tokenization rather than data access.
- Hardened `scripts/run.sh` again so the next compute job can auto-tokenize the full local corpus before training if `/home/user/data/wikitext-103/*.pt` is still missing, instead of silently falling back to the smoke subset.
- Kept the milestone at `method_runs` because the latest honest result is still a negative reproduction attempt rather than support for the paper's claim.

### [2026-04-09 11:39] - method_runs
- Reviewed completed job `10f03494-2b5`, which successfully auto-tokenized the full WikiText-103 corpus and ran the 2000-step comparison on full data.
- The result is still below `core_claim`: LSSAR improved over its smoke-subset numbers but remained worse than softmax at every measured evaluation length, and passkey retrieval stayed at `0.0` for both models.
- Updated `scripts/run.sh` so the next submission moves toward the paper's actual scale: default model size is now `gpt2` with conservative `BATCH_SIZE=2` and `EVAL_BATCH_SIZE=1`, plus a reduced default of `1500` steps to fit the test-node budget.

### [2026-04-09 12:03] - method_runs
- Reviewed completed job `58e9a1cc-37a`, which reached the GPT-2-scale full-data LSSAR run and reported improving validation loss through at least step 120 before aborting with exit code `135`.
- The failure is most likely checkpoint-related rather than algorithmic: the run left a single `1.4G` `lssar_best.pt` and never started the softmax baseline, which is consistent with checkpoint payload or serialization pressure at GPT-2 scale.
- `method/train.py` now saves model-only best checkpoints by default, only writes periodic step checkpoints when explicitly requested, and tolerates resume checkpoints that omit optimizer state. `scripts/run.sh`, `scripts/method.sh`, and `scripts/baseline.sh` now disable step checkpointing for evaluation-focused runs.

## Stop Justification
- The workspace now contains a complete, scored, matched `5000`-step GPT-2 full-WikiText comparison using the paper's actual LSSAR computation and a matched softmax baseline.
- That comparison remains below `core_claim`: softmax is better at `1k`, `2k`, and `4k`, LSSAR is only slightly better at `8k`, and passkey retrieval is tied at `0.0`.
- Further progress would require moving materially closer to the paper's original scale (more data and/or substantially more training budget) rather than another small local fix. Within the present budget envelope, stopping is more honest than continuing to submit speculative runs that do not change the conclusion.
