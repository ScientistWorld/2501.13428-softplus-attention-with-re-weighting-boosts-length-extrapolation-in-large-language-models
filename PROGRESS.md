# Progress

## Current Status
Audit found that the prior submitted job never reached training because the container build failed before execution. The environment and evaluator have now been repaired so the next submission can actually train matched LSSAR and Softmax models and emit `scoring/scores.json`.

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
- No valid reproduced metrics yet.
- The previous `core_claim` was not trustworthy.
  - Earlier auditing already showed the old `run.sh` and `method/train.py` interfaces did not match.
  - This turn's audit additionally confirmed the later "fixed" submission still produced no checkpoints or scores because `environment/container.def` failed to build from Docker Hub.
- Local CPU smoke validation now confirms the repaired training entrypoint can execute the actual LSSAR model end to end on real text and write checkpoints.

## What Remains
1. Submit the repaired offline container + training/evaluation pipeline to the cluster.
2. Inspect the first real `scoring/scores.json` and determine whether the run remains at `method_runs` or supports `core_claim`.
3. If the first repaired GPU run succeeds but is too weak, scale steps or context length within budget and resubmit.
4. Finish full-corpus tokenization only if the repaired GPU path is stable enough to justify it.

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

## Deviations From Paper
- Dataset substitute: WikiText-103 instead of FineWeb-10B, because FineWeb-scale training is not realistic within the current 10 GPU-hour budget.
- Model scale: `gpt2-s` (~45M) instead of GPT-2 124M for the first validation run, to keep the comparison within budget.
- Evaluation scope for the current milestone target is narrowed to the paper's central claim:
  - `length_extrapolation`
  - `passkey_retrieval`
- Downstream task and symbolic-regression experiments are not yet part of the active target for this turn.
