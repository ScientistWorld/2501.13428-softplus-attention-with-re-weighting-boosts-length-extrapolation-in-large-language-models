# Progress

## Current Status
Reworked the workspace from a broken synthetic-data pipeline into a real-text Wikitext-103 reproduction path. A local offline smoke subset is now prepared; the next step is a GPU smoke-test job that trains matched LSSAR and Softmax models and evaluates length extrapolation plus passkey retrieval.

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
- The previous workspace claim was not trustworthy because the old `run.sh` used arguments that did not match `method/train.py`, so that pipeline could not have completed as written.

## What Remains
1. Run a GPU smoke test on the repaired pipeline.
2. Inspect `scoring/scores.json` and determine whether the run reaches `method_runs` only or supports `core_claim`.
3. If the smoke test passes, scale training steps up within budget and resubmit.
4. Finish full-corpus tokenization only if the smoke run indicates the training path is stable enough to justify it.

## Issues Encountered
- `scripts/run.sh` was broken: it passed `--tokens_path` to `method.train`, while `train.py` required `--train_tokens` and `--val_tokens`.
- `method/train.py` imported `gpt_lssar` from the wrong module path for `python -m method.train`.
- The original `scripts/download.sh` tried to write to `/home/user/shared/datasets`, which is read-only here.
- The old download path used an S3 URL that now returns an unusable redirect.
- The official code repo is effectively empty, so the paper text is the only reliable algorithm reference.
- Full-train tokenization on the login node is unnecessary for the first validation step and risks wasting turn time, so the first submitted job uses the prepared smoke subset instead.

## Deviations From Paper
- Dataset substitute: WikiText-103 instead of FineWeb-10B, because FineWeb-scale training is not realistic within the current 10 GPU-hour budget.
- Model scale: `gpt2-s` (~45M) instead of GPT-2 124M for the first validation run, to keep the comparison within budget.
- Evaluation scope for the current milestone target is narrowed to the paper's central claim:
  - `length_extrapolation`
  - `passkey_retrieval`
- Downstream task and symbolic-regression experiments are not yet part of the active target for this turn.
