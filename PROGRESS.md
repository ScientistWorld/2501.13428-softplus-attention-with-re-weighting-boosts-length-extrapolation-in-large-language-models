# Progress

## Current Status
The implementation remains faithful to the paper's two-stage LSSAR attention and the evaluation code remains separate from `method/`. The strongest completed result is now a fully scored `5000`-step GPT-2 124M full-WikiText-103 comparison in `scoring/scores_fullwt103_steps5000.json`.
That comparison still does not support `core_claim`. On the saved best checkpoints, LSSAR is worse than softmax at `1k`, `2k`, and `4k` validation loss, and only slightly better at `8k` (`6.0891` vs `6.1208`). Passkey retrieval remains `0.0` for both methods at every tested length. This workspace therefore ends as an honest `method_runs` reproduction with stable, reusable infrastructure but without experimental support for the paper's central claim under the accessible budget and scale.

## What Works

### Paper Analysis
- Read and analyzed paper `2501.13428`.
- Confirmed the core method is the paper's two-stage attention:
  - LSSA: RoPE + `l2`-normalized `Q,K` + `(log d * log N)` scaling + `Softplus` + causal mask + rowwise `l1` normalization
  - LSSAR: LSSA followed by `ReLU(A * N - O)^p` and a second rowwise `l1` normalization
- Confirmed the public GitHub repo exists but currently contains no usable implementation, so the workspace implementation must stand on the paper text.

### Implementation
1. `method/lssar_attention.py`
   - Active `LSSARAttentionFallback` matches the paper's computation.
   - Legacy `LSSARAttention` now uses the same lower-triangular causal mask as the active path, removing a dormant inconsistency.
2. `method/gpt_lssar.py`
   - GPT-style decoder with RoPE and either LSSAR or Softmax attention.
3. `method/train.py`
   - Fixed import path so `python -m method.train` works.
   - Added backward-compatible `--tokens_path` alias while keeping explicit `--train_tokens` and `--val_tokens`.
4. `eval/evaluate_model.py`
   - Evaluates only from `eval/`, not `method/`.
   - Measures two experiments we can honestly reproduce here: `length_extrapolation` and `passkey_retrieval`.
5. `scripts/download.sh`
   - Replaced the broken S3-based Wikitext flow with a working Hugging Face parquet download and local conversion to raw text plus token tensors.
   - Falls back to workspace-local data because `/home/user/shared/datasets` is read-only in this environment.
   - Prepared a compact offline subset in `data/wikitext-103-smoke/` for the first GPU validation run.
6. `scripts/run.sh`
   - Rewritten into a coherent offline job: train LSSAR, train Softmax baseline, run evaluation, write `scoring/scores.json`.
7. `scripts/method.sh`, `scripts/baseline.sh`, `scripts/evaluate.sh`, `scripts/reproduce.sh`, `scripts/run_eval.py`
   - Updated to use the same tokenized dataset and scoring format.

## Results Achieved
- Honest reproduced metrics now exist for matched LSSAR and softmax runs on the same GPT-2 full-data setup.
- The previous `core_claim` was not trustworthy, but that part of the audit is now resolved: the workspace can train, evaluate, and write tagged score files end to end on the cluster.
- The stability fix to the paper's sharpening stage worked:
  - LSSAR no longer diverges around step `179`; it now stays finite through the full `3000`-step GPT-2 full-data schedule.
  - Best-checkpoint length-extrapolation losses from `scoring/scores_fullwt103_steps3000.json` are:
    - LSSAR: `6.3635 / 6.2014 / 6.2372 / 6.2976` at `1k / 2k / 4k / 8k`
    - Softmax: `6.1994 / 6.0550 / 6.1290 / 6.2986` at `1k / 2k / 4k / 8k`
  - This is still below `core_claim`, but it is materially better than the prior `1500`-step LSSAR run and nearly matches softmax at `8k`.
  - Passkey retrieval remains `0.0` for both models at all tested lengths.
- The staged `5000`-step GPT-2 LSSAR continuation is now complete rather than partial:
  - `checkpoints/lssar_gpt2_p15_fullwt103_steps5000/lssar_step5000.pt` now exists as the final optimizer-bearing checkpoint.
  - `checkpoints/lssar_gpt2_p15_fullwt103_steps5000/lssar_results.json` reports `final_val_loss=6.1558`.
  - The same JSON reports length-extrapolation losses of `6.1690 / 5.9880 / 6.0286 / 6.0972` at `1k / 2k / 4k / 8k`.
  - The workspace log also records the terminal in-training validation point at `step=5000 val_loss=6.1479` with `6.1070 / 6.1278 / 5.9878 / 6.0625` at `1k / 2k / 4k / 8k`.
- The staged `5000`-step GPT-2 softmax baseline is now also complete:
  - `checkpoints/softmax_gpt2_fullwt103_steps5000/softmax_best.pt` now exists as the matched baseline checkpoint.
  - `checkpoints/softmax_gpt2_fullwt103_steps5000/softmax_results.json` reports `final_val_loss=5.9664`.
  - The same JSON reports length-extrapolation losses of `5.9835 / 5.8330 / 5.9290 / 6.1294` at `1k / 2k / 4k / 8k`.
  - The terminal in-training validation point at `step=5000` is `5.9600`, with `5.8960 / 5.9642 / 5.8843 / 6.0973` at `1k / 2k / 4k / 8k`.
- Tagged score snapshots for the latest trustworthy GPT-2 run are preserved under:
  - `scoring/scores_fullwt103_steps3000.json`
  - `scoring/scores_lssar_fullwt103_steps3000.json`
  - `scoring/scores_softmax_fullwt103_steps3000.json`
- The matched `5000`-step GPT-2 comparison is now fully scored under:
  - `scoring/scores_fullwt103_steps5000.json`
  - `scoring/scores_lssar_fullwt103_steps5000.json`
  - `scoring/scores_softmax_fullwt103_steps5000.json`
- The final scored `5000`-step comparison is:
  - LSSAR: `6.1523 / 6.0006 / 6.0290 / 6.0891` at `1k / 2k / 4k / 8k`
  - Softmax: `5.9659 / 5.8461 / 5.9282 / 6.1208` at `1k / 2k / 4k / 8k`
  - Passkey retrieval: `0.0` for both models at `1k / 1.5k / 4k / 8k`

## What Remains
1. Re-run at a much larger training scale or with the paper's original-scale data budget if substantially more GPU time becomes available.
2. Investigate whether the remaining gap is caused by the current unavoidable scale substitute, rather than by a coding error, using a larger-model or longer-training continuation outside the present budget envelope.

## Issues Encountered
- `scripts/run.sh` was broken: it passed `--tokens_path` to `method.train`, while `train.py` required `--train_tokens` and `--val_tokens`.
- `method/train.py` imported `gpt_lssar` from the wrong module path for `python -m method.train`.
- The original `scripts/download.sh` tried to write to `/home/user/shared/datasets`, which is read-only here.
- The old download path used an S3 URL that now returns an unusable redirect.
- The official code repo is effectively empty, so the paper text is the only reliable algorithm reference.
- Full-train tokenization on the login node is unnecessary for the first validation step and risks wasting turn time, so the first submitted job uses the prepared smoke subset instead.
- `environment/container.def` used `Bootstrap: docker` with `ubuntu:22.04`, and the cluster build failed with Docker Hub unauthenticated rate limits before the previous job could start.
- `eval/evaluate_model.py` hardcoded the full-corpus validation tensor path, so standalone evaluation failed when only the smoke subset was available.
- Direct execution of `python eval/evaluate_model.py` also failed because it did not put the workspace root on `sys.path`.
- The repaired setup still inherited a non-writable shared Hugging Face cache path at runtime, which could break tokenizer/model utility initialization before the training logs started.
- The job wrappers also did not explicitly force offline local-only artifact loading, making the compute-node behavior less deterministic than intended.
- The most recent test-node failure in `/home/user/jobs/71ee046e-562/result.json` was concrete: `ModuleNotFoundError: No module named 'torch'` during the first inline Python preflight in `scripts/run.sh`.
- Root cause of that failure: `environment/setup.sh` installed packages under `/home/user/.local`, but `/home/user` is bind-mounted to the workspace on compute nodes, hiding overlay-installed packages in that location.
- The full tokenized dataset files expected at `/home/user/data/wikitext-103/train_tokens.pt` and `/home/user/data/wikitext-103/valid_tokens.pt` are not present, so the current run path necessarily falls back to the prepared smoke subset.
- The subsequent environment retry failed before job submission because `uv pip install --system` attempted to create `/usr/local/lib/python3.10/dist-packages/nvidia`, which is not writable in the setup overlay.
- Job `d7efbcb0-5bc` failed at the first inline Python preflight in `scripts/run.sh` with `ModuleNotFoundError: No module named 'torch'` even though `logs/setup.log` shows `torch` imported successfully during setup from `/root/.local/lib/python3.10/site-packages`.
- Job `6fc9311e-a1a` showed that the wrapper-side `PYTHONPATH` fix worked: `sys.path` on the compute node included `/root/.local/lib/python3.10/site-packages`, but `torch` was still missing there at runtime.
- Root cause of the newest failure is therefore not a missing environment variable anymore; it is the install target itself.
- The subsequent environment rebuild also failed before job submission because `/opt/researchgym/python/site-packages` is not writable in the setup overlay.
- The environment now targets `/home/user/environment/python/site-packages`, using the mounted workspace as the persistence layer for installed packages instead of relying on overlay-writable container paths.
- Job `c9f1c610-11a` showed that the workspace-local runtime path is visible on the compute node, but the directory itself still does not exist there, so setup-time installs into that path are also not persisting.
- The current fix is to stop installing Python packages in `setup.sh` entirely and instead unpack the predownloaded local wheelhouse inside the job via `scripts/bootstrap_python.sh` before any training or evaluation code runs.
- The next environment build still failed because `setup.sh` treated a missing `/home/user/data/wheels` as fatal, but that path is not guaranteed to exist during setup even though it is available at runtime inside the submitted job.
- `setup.sh` now exits successfully when the wheelhouse is unavailable and defers all dependency materialization to the runtime bootstrap path where the workspace bind mount is present.
- Job `2fb1cbe1-776` proved that the runtime bootstrap executes and can unpack the local wheelhouse, but `torch` still failed to import because the wheelhouse was missing the separate cu124 `nvidia-*` dependency wheels.
- The local wheelhouse now includes those CUDA dependency wheels, and `scripts/bootstrap_python.sh` exports the extracted `nvidia/*/lib` directories into `LD_LIBRARY_PATH` so `torch` can resolve `libcudart`, `libcublas`, and the rest at runtime.
- The bootstrap path now uses offline `pip install --target` instead of raw wheel extraction, because raw extraction of the torch wheel leaves an invalid `torch/_C` layout.
- A local import check on the login node is not a faithful validation for this bootstrap path because the login node uses Python 3.12 while the compute container uses Python 3.10; the wheelhouse is intentionally cp310.
- Job `caeedeb2-cdc` showed that the compute container does not expose `pip` by default at runtime, so the offline bootstrap failed before it could install the local wheels.
- Job `a0a97a0a-032` showed that the compute container exposes none of `python3 -m pip`, `python3 -m ensurepip`, or `uv`, so installer-based offline bootstrapping is impossible in that runtime.
- `scripts/bootstrap_python.sh` now uses pure Python wheel extraction again, because that is the only bootstrap path that does not rely on unavailable installer tooling in the compute container.
- Raw torch wheel extraction needs one torch-specific cleanup step: the extracted `torch/_C/` stub package must be removed so Python imports the compiled `torch/_C*.so` extension instead of the stub directory.
- Job `8d675594-992` progressed one step further and failed inside that extraction block with `KeyError: 'WHEELHOUSE'`, which was a shell export bug rather than a missing resource or a PyTorch/runtime incompatibility.
- Job `1b5f39c3-8df` progressed past that export bug and failed when `rm -rf /home/user/environment/python/site-packages` returned `Directory not empty`, so the current blocker is repeated-run cleanup of the persisted wheel extraction target.
- Job `1f7de60d-541` is the first real cluster execution of the reproduction pipeline: the offline bootstrap succeeded, tokenizer loading succeeded, and the LSSAR smoke run completed all 120 GPU training steps and wrote validation results with `final_val_loss=8.4504`.
- That same job failed only when starting the softmax baseline. The error is a concrete code bug in `method/gpt_lssar.py`: the softmax model instantiated a fresh `RoPE(...)` inside `forward()`, leaving its buffer on CPU and causing `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`.
- Job `3d2d2b01-3de` exited with code 0 but produced only the Hive header in stdout/stderr and no new checkpoints or scores. Root cause: once the workspace-local Python tree already existed, the sourced `scripts/bootstrap_python.sh` fast path hit `exit 0`, which exited the parent `scripts/run.sh` before any training or evaluation commands ran.
- Job `05dcfb69-ed7` completed end to end and wrote `scoring/scores.json`. It produced real LSSAR metrics:
  - `val_loss_1k=8.5443`, `val_loss_2k=8.4434`, `val_loss_4k=8.4548`, `val_loss_8k=8.4913`
  - passkey retrieval remained `0.0` at every tested length in this tiny smoke regime.
- The same run also trained the softmax baseline and saved its checkpoint/results under `checkpoints/softmax_gpt2-s/`, but standalone evaluation failed because `eval/evaluate_model.py` did not yet include the new `blocks.*.attn.rope.inv_freq` buffers introduced by the baseline RoPE fix.
- The training-time softmax baseline results already show that the current 120-step smoke setup does not support the paper's claim yet: `softmax_results.json` reports lower validation loss than LSSAR at every tested length. That means the workspace is still below `core_claim`, not that the method is invalid; the regime is simply too undertrained to be persuasive.
- Job `58e9a1cc-37a` finally exercised the GPT-2-scale full-data path and got well into LSSAR training (`step=120 val_loss=7.4281`) before aborting with exit code `135`.
- That run left only a single `1.4G` `lssar_best.pt` in `checkpoints/lssar_gpt2_p15_fullwt103_steps1500/` and never reached the softmax stage, which points to checkpoint payload size or checkpoint serialization pressure rather than a modeling bug in the paper method.
- `method/train.py` now saves compact model-only best checkpoints by default and disables periodic/final step checkpoints unless explicitly requested for resumable runs. The job entrypoints now pass `--save_every 0` so evaluation jobs do not write duplicate full snapshots.
- Job `beba2b0b-d0f` completed the full GPT-2 comparison and wrote `scoring/scores.json` plus tagged score files.
  - LSSAR best-checkpoint extrapolation losses: `7.3455 / 7.1598 / 7.1822 / 7.2320` at `1k / 2k / 4k / 8k`
  - Softmax best-checkpoint extrapolation losses: `6.4873 / 6.3253 / 6.3766 / 6.5096`
  - Passkey retrieval stayed `0.0` for both models at all tested lengths.
- The same GPT-2 run exposed the current method-side blocker clearly: `logs/lssar_train.log` stays finite through `step=160 val_loss=7.3237`, then the training loss turns `nan` at step 179 and every later validation is `nan`. The best checkpoint is therefore taken from the pre-divergence phase instead of the full run.
- `method/lssar_attention.py` now computes the sharpening stage in a stable equivalent form: `ReLU(A * N - O)^p` is evaluated in float32 log-space before the required rowwise `l1` normalization, which preserves the algorithm while avoiding overflow in the intermediate `pow`.
- The latest completed GPT-2 run confirms that the numerical-stability issue is fixed, but it also shows a remaining scientific gap rather than an engineering failure: LSSAR still underperforms the softmax baseline at all measured extrapolation lengths even after stable 1500-step training.
- Earlier failed GPT-2 runs left oversized `*_step*.pt` artifacts in the checkpoint directories; `scripts/run.sh` now deletes those stale step/final snapshots before each training stage so the next result is easier to audit and compare.
- Job `bdc3cdd1-616` exited with `-9` and left no `steps3000` artifacts in `checkpoints/`, `logs/`, or `scoring/`, which means the previous generic `logs/*.log` files remained stale from the earlier 1500-step run. `scripts/run.sh` now writes run-tagged log files (`lssar_train_${RUN_TAG}.log`, `softmax_train_${RUN_TAG}.log`, `eval_${RUN_TAG}.log`) and then copies them to the generic names for convenience.
- Job `7e171040-0d9` exited with code `2` before producing any new `steps5000` artifacts. The root cause was a wrapper bug in `scripts/run.sh`: in staged `lssar_only` mode, the script still resolved `SOFTMAX_BEST` with `ls ... | head -1` under `set -euo pipefail`, and an empty softmax checkpoint directory is enough to terminate the whole job. Checkpoint discovery is now nullglob-safe and evaluation-only.
- Job `3386b1d5-b8b` confirms that the staged `lssar_only` path now runs correctly on the cluster and resumes from `lssar_step1600.pt`, but it was killed with `-9` again before reaching the next resumable checkpoint. The workspace log now reaches `step=2080`, including a new validation point at `step=1920 val_loss=6.5090`, so the next fix is operational rather than algorithmic: shorten the optimizer-bearing checkpoint interval from `800` to `320` steps.
- Job `9815802a-b39` completed the staged `5000`-step GPT-2 full-data LSSAR branch successfully. That removes the repeated-kill blocker for the method stage itself; the remaining gap is now a missing matched `5000`-step softmax run and the final evaluation pass for that tag.
- Job `2c2f6abc-4cc` completed the staged `5000`-step GPT-2 full-data softmax branch successfully. The remaining gap is now only the standalone evaluation pass that writes the matched comparison into `scoring/scores*.json`.
- Job `fa7366d3-058` completed the `eval_only` pass and wrote the first fully matched `5000`-step scored comparison. The result confirms that this reproduction remains below `core_claim` on the accessible GPT-2/WikiText budget.

## Deviations From Paper
- Dataset substitute: WikiText-103 instead of FineWeb-10B, because FineWeb-scale training is not realistic within the current 10 GPU-hour budget.
- Model scale: `gpt2-s` (~45M) instead of GPT-2 124M for the first validation run, to keep the comparison within budget.
- Evaluation scope for the current milestone target is narrowed to the paper's central claim:
  - `length_extrapolation`
  - `passkey_retrieval`
- Downstream task and symbolic-regression experiments are not yet part of the active target for this turn.
- Training scale is still substantially below the paper: the completed scored run used only 120 update steps on a smoke subset. The next submitted job raises the default comparison to 800 steps to test whether the claimed extrapolation gap emerges once the models are less undertrained.
- The current GPT-2-scale retry still uses `1500` steps on one test-node GPU rather than the paper's larger-scale budget, but now removes resumability-oriented checkpoint overhead so the comparison can finish within the environment constraints.
- The current GPT-2-scale retry still uses a single GPU rather than the paper's larger-scale budget. The next submission keeps the same stable full-data comparison target of `3000` steps but moves off the 1-hour test queue so the run can finish and produce real `steps3000` artifacts.
