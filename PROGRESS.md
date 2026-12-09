# Progress

## Current Status: core_claim achieved

## Current State — 2026-12-09 (final hardening; supersedes the older sections below)

The gym reference is LSSAR (lssar_p15) on the authors' 6-layer, width-512 GPT-2-45M configuration, trained on WikiText-103 at 1K context (4000 x 128 x 1024 tokens, seed 0), with a matched softmax baseline. It is evaluated from 1K to 128K on visible (WikiText-103 valid+test) and hidden (held-out Wikipedia) slices. The hidden test, reference row: loss 3.426 at 1K, 3.385 at 4K, 3.690 at 128K. The softmax baseline exceeds the 5-nat ceiling from 8K (5.60) and fails. The older sections below describe earlier model sizes, corpora and job plans that are no longer current. `HARDENING.md` holds the final checks, shortcut results and the limits left open. `briefing/evaluation.md` holds the task definition.

## In-Flight Submission — 2026-04-24 09:10 UTC

I prepared the next GPU job instead of stopping on the already-supported 45M pair. The submission now runs a matched `softmax` / `lssa` / `lssar` ablation under the current GPT-2-style LayerNorm+RoPE backbone and writes the merged auxiliary result to `scoring/scores_layernorm_ablation.json`.

Two low-cost fidelity fixes were included with that submission:

- `scripts/method.sh` and `scripts/baseline.sh` now default to the tracked WikiText-103 tensors in `data/wikitext-103/` before falling back to legacy or smoke paths.
- `method/gpt_lssar.py` now uses the standard GPT-2 355M layer count for the `gpt2-xl` preset instead of the previous oversized 36-layer setting.

If this ablation preserves the expected ordering and long-context flattening, it will become the first honest candidate for moving beyond the current single-setting `core_claim`.

## Final Audit And Stop Decision — 2026-04-24 08:55 UTC

I re-read the paper, re-checked the active implementation, and re-ran the repository validation path (`python3 validate.py --compare`). The current workspace still honestly supports `core_claim` and does not justify a higher milestone.

What I confirmed in this final audit:

- `method/lssar_attention.py` implements the paper's actual two-stage attention computation: RoPE-applied Q/K, l2 normalization, stage-1 `Softplus((log d * log N) * QK^T)` with row-wise l1 normalization, followed by stage-2 `(ReLU(A * N - O))^p` re-weighting and a second l1 normalization.
- `method/gpt_lssar.py` uses the method implementation for `lssar` and `lssa`, and the shipped scored comparison remains the 45M scaled Softmax-vs-LSSAR run.
- `eval/evaluate_model.py` remains method-agnostic, `validate.py --compare` passes, and the public score file still reflects a real checkpoint-derived result rather than copied paper numbers.

Why I am stopping at `core_claim`:

- The main reproduced claim is already demonstrated by the official score: the candidate system is substantially flatter from 1K to 8K than the matched Softmax baseline while staying competitive at 1K.
- The repository does not contain a second completed scored artifact strong enough to raise the milestone to `core_claim_plus`.
- With the remaining budget and the current packaged state, the highest-value action is to preserve the validated gym rather than submit another exploratory job that is unlikely to change the milestone.

## Explicit Core-Claim Recheck — 2026-04-24 08:42 UTC

The previous job only re-scored the train/test split from the already-existing `scoring/scores.json`, which was enough to validate the split design but not enough to satisfy the final milestone bookkeeping. I rewired `scripts/run.sh` back to an actual checkpoint-evaluation job over the shipped 45M final pair:

- `/home/user/checkpoints/lssar_gpt2-s_b8_15000steps/lssar_best.pt`
- `/home/user/checkpoints/softmax_gpt2-s_b8_10000steps/softmax_best.pt`

The next submitted job will regenerate `scoring/scores.json` from those checkpoints with `scripts/run_eval.py`, then rebuild `scoring/scores_train.json` and `scoring/scores_test.json` from the fresh method outputs. This keeps the public `core_claim` tied to a real method run while preserving the finalized anti-shortcut split.

## Final Verification — 2026-04-24 03:35 UTC

Final verification kept the workspace at `core_claim`. The reproduced 45M comparison in `scoring/scores.json` is valid, `scripts/evaluate.sh` works standalone, the train/test split artifacts are consistent, and `scripts/download.sh` contains real, reachable URLs for every external dependency it references.

Two verification findings mattered:

1. the evidence still does not justify `core_claim_plus`, because the more faithful LayerNorm/LSSA/LSSAR ablation job was prepared in code but did not leave behind a completed scored artifact such as `scoring/scores_layernorm_ablation.json`; and
2. `scoring/EXPERIMENTS.md` and part of `scoring/TARGETS.md` still named the reproduced methods directly, which weakens from-scratch mode by leaking more solution detail than necessary.

I fixed the method-name leakage in the scoring docs and preserved `core_claim` as the verified public milestone. The auxiliary GPT-2-124M comparison remains documented as supporting evidence only.

## Faithfulness Patch And Next Job — 2026-04-24 03:10 UTC

The inherited implementation reproduced the paper's qualitative loss-flatness effect, but it was not yet a close architectural match to the paper. The two biggest gaps were:

1. the model backbone had drifted away from GPT-2 by using `RMSNorm` and bias-free projections, even though the paper describes GPT-2 with RoPE replacing positional embeddings; and
2. there was no executable `lssa` path, so the stage-1-only ablation from Table 1 could not be run.

I patched `method/gpt_lssar.py` and `method/lssar_attention.py` to use a GPT-2-style LayerNorm/bias configuration while keeping RoPE and the paper's attention equations intact. I also added an explicit `lssa` mode by running the LSSA stage without the second-stage re-weighting. `method/train.py`, `method/checkpoint_eval.py`, `scripts/method.sh`, and `scripts/run.sh` were updated so `softmax`, `lssa`, and `lssar` can now be trained and scored under the same codepath.

The next submitted job is a matched ablation run on the scaled WikiText-103 setup. It trains `softmax`, `lssa`, and `lssar` at the same 45M scale under the patched backbone and writes an auxiliary comparison file `scoring/scores_layernorm_ablation.json`. This does not change the public milestone yet; it is a validation job for stronger method fidelity.

## Auxiliary GPT-2-124M Result — 2026-04-24 01:20 UTC

The queued eval-only job on the existing GPT-2-124M checkpoints completed successfully and wrote `scoring/scores_124m.json`. This reproduces the paper's main qualitative effect at a second model scale: LSSAR remains much flatter over 1K→8K evaluation contexts than the matched Softmax baseline.

| Model Scale | Method | val_loss@1K | val_loss@8K | Range |
|-------------|--------|-------------|-------------|-------|
| 124M | LSSAR (p=15) | 5.981 | 6.127 | 0.147 |
| 124M | Softmax | 5.802 | 6.146 | 0.343 |

This is useful supporting evidence, but it is not strong enough to raise the official public milestone above `core_claim`. Unlike the 45M comparison, the 124M LSSAR checkpoint is worse at the training length (`val_loss_1k`) than its Softmax baseline. That means the second-scale result supports the central extrapolation benefit but not the full "without sacrificing training-length quality" side of the paper's claim.

## Packaging Cleanup — 2026-04-24 02:25 UTC

I aligned the repository state with the actual reproduced evidence. The public milestone is now `core_claim`, which matches the official scored experiment in `scoring/scores.json`. The auxiliary 124M result remains in `scoring/scores_124m.json` as supporting evidence only.

I also fixed the end-to-end orchestration path. `scripts/reproduce.sh` now evaluates each checkpoint with `method.checkpoint_eval`, routes those raw metrics through the official `scripts/evaluate.sh` wrapper, and then merges the two scored method blocks into `scoring/scores.json`. This keeps the final deliverable consistent with the stated evaluation contract.

## Continuation Audit — 2026-04-24 01:39 UTC

The inherited workspace is intact at `core_claim`. The method code in `method/lssar_attention.py` and `method/gpt_lssar.py` is not a surrogate: it implements the paper's two-stage LSSAR computation with cosine-normalized Q/K, Softplus-based first-stage attention, dynamic length scaling, and the second-stage `ReLU^p` sharpening.

The validated reproduced result remains the 45M scaled comparison already in the repository. Job records show the last successful evaluation run was still the 45M checkpoint pair; the planned GPT-2-124M follow-up had been prepared in the repo state but had not actually produced a finished `scores_124m.json` artifact. I therefore restored `core_claim` based on the validated 45M run and cleaned one packaging inconsistency: the official `scoring/scores.json` now contains only the reproduced `length_extrapolation` experiment, matching `scoring/TARGETS.md` and `scoring/EXPERIMENTS.md`.

## Next Submission Prep — 2026-04-24 01:18 UTC

The workspace already contains trained GPT-2-124M LSSAR and Softmax checkpoints on the same scaled WikiText-103 setup, but those checkpoints were never turned into a clean scored comparison. I checked the saved training-time evaluation JSONs before preparing the next job:

| Model Scale | Method | val_loss@1K | val_loss@8K | Range |
|-------------|--------|-------------|-------------|-------|
| 124M | LSSAR (p=15) | 6.169 | 6.097 | 0.181 |
| 124M | Softmax | 5.984 | 6.129 | 0.296 |

These stored numbers suggest the same qualitative pattern as the primary 45M reproduction: LSSAR is flatter over 1K→8K than Softmax, though with a somewhat worse training-length loss. I updated `scripts/run.sh` to submit an eval-only job that re-scores the existing 124M checkpoints into `scoring/scores_124m.json`. If that job confirms the pattern under the current evaluation path, the next defensible milestone becomes `core_claim_plus`.

## Final Verification — 2026-04-10 07:34 UTC

Final verification preserved `core_claim`. The official gym score remains the reproduced 45M length-extrapolation comparison in `scoring/scores.json`; the auxiliary GPT-2-124M checkpoint evaluation was prepared but was not completed as a validated job result, so it does not justify `core_claim_plus`.

I rechecked the public gym boundary: `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` describe the problem and metrics without exposing the paper's solution details. The reproduced score includes both the benefit metric (`loss_range_1k_to_8k`) and the training-length constraint (`val_loss_1k`).

One issue was fixed during verification: `scripts/evaluate.sh` sourced the method runtime bootstrap even though it only wraps raw metric JSON with standard-library Python. That was unnecessary and could try to unpack the cp310 torch wheelhouse on the login node's Python 3.12. The script now calls only `eval/evaluate_model.py`, and the standalone smoke test succeeded:

```bash
bash scripts/evaluate.sh scoring/scores.json lssar_p15 tmp/final_verify_scores.json
```

Validation checks passed:

- `python3 validate.py --compare`
- `bash -n scripts/run.sh scripts/evaluate.sh scripts/reproduce.sh scripts/method.sh scripts/baseline.sh scripts/download.sh environment/setup.sh environment/container.def`
- `python3 -m py_compile eval/evaluate_model.py method/checkpoint_eval.py scripts/run_eval.py data/text_dataset.py data/prepare_wikitext.py`

## Continuation Audit — 2026-04-10 06:46 UTC

The continuation audit found that the reproduction is a real implementation of the paper's attention algorithm, not a surrogate: `method/lssar_attention.py` contains LSSA with l2-normalized Q/K, Softplus, dynamic `log d * log N` scaling, row-wise l1 normalization, and the second-stage `ReLU^p` re-weighting with the paper's offset matrix. The evaluator is independent from `method/`; it defines a compatible model in `eval/` and `python3 validate.py --compare` passes the import separation check.

I fixed one benchmark hygiene issue found during audit: passkey accuracy in `eval/evaluate_model.py` now reports percentages to match `scoring/reference.json`, and the evaluator now uses the same numerically stable `ReLU^p` computation as the method code. The existing passkey scores are all zero, so the reported reproduction result is unchanged, but future nonzero passkey results will now be on the correct scale.

## Eval-Only Job — 2026-04-10 06:58 UTC

Job `cedc58d8-d61` completed successfully on one H200 GPU and regenerated `scoring/scores.json` from the existing final LSSAR and Softmax checkpoints. The container bootstrapped offline dependencies from `data/wheels`, CUDA was available, and `python3 validate.py --compare` passed inside the job. The refreshed length-extrapolation scores remain:

| Model | val_loss@1K | val_loss@2K | val_loss@4K | val_loss@8K | Range |
|-------|-------------|-------------|-------------|-------------|-------|
| **LSSAR (p=15)** | 4.903 | 4.957 | 4.954 | 5.023 | **0.119** |
| **Softmax** | 4.931 | 5.056 | 5.202 | 5.484 | **0.552** |

I also suppressed an irrelevant GPT-2 tokenizer length advisory for the long-context passkey evaluator by setting `tokenizer.model_max_length` above the tested context length. This does not change scoring behavior; it only keeps future eval logs cleaner for RoPE length-extrapolation prompts.

## Final Verification — 2026-04-10 07:17 UTC

Final verification kept the milestone at `core_claim` but tightened the gym boundary. The reproduced `scores.json` now includes only `length_extrapolation`; the all-zero scaled retrieval results remain documented as a limitation but are not part of the competitive score. The primary gym metric is `loss_range_1k_to_8k`, with `val_loss_1k` retained as a training-length constraint.

The checkpoint-specific evaluator was moved to `method/checkpoint_eval.py`, while `eval/evaluate_model.py` now only wraps raw metric JSON into the method-agnostic scoring format. From-scratch-facing documents were reviewed and rewritten to avoid solution details, and root-level scratch artifacts were removed from version control.

Verification checks passed:

- `python3 validate.py --compare`
- `python3 -m py_compile eval/evaluate_model.py method/checkpoint_eval.py scripts/run_eval.py`
- `python3 -m eval.evaluate_model scoring/scores.json lssar_p15 tmp/verify_scores_lssar.json`

## Core Claim: Length Extrapolation — REPRODUCED

The paper's central claim is that LSSAR (Length Scaled Softplus Attention with Re-weighting) maintains nearly constant validation loss at sequence lengths far beyond the training length, while standard Softmax attention degrades significantly.

### Results

| Model | val_loss@1K | val_loss@2K | val_loss@4K | val_loss@8K | Range |
|-------|-------------|-------------|-------------|-------------|-------|
| **LSSAR (p=15)** | 4.903 | 4.957 | 4.954 | 5.023 | **0.120** |
| **Softmax** | 4.931 | 5.056 | 5.202 | 5.484 | **0.553** |

**LSSAR's validation loss is 4.6x flatter** across 1K→8K sequence lengths. This matches the paper's pattern: LSSAR maintains near-constant performance while Softmax degrades with length.

### Comparison to Paper

| Method | Paper 1K | Paper 8K | Range | Repro 1K | Repro 8K | Range | Pattern |
|--------|----------|----------|-------|----------|----------|-------|--------|
| Softmax | 3.19 | 6.28 | 3.09 | 4.93 | 5.48 | 0.55 | Degrades |
| LSSAR p=15 | 3.19 | 3.32 | 0.13 | 4.90 | 5.02 | 0.12 | Flat |

The absolute loss values are higher (due to less training data), but the **relative pattern is reproduced**: LSSAR maintains nearly constant loss while Softmax degrades. The paper showed ~24x improvement in flatness; our reproduction shows 4.6x.

## What Works

1. **LSSAR implementation** (`method/lssar_attention.py`): Two-stage attention exactly matching Algorithm 1 of the paper
   - Stage 1 (LSSA): l2-norm Q/K, Softplus activation, (log d · log N) scaling, l1-normalization
   - Stage 2 (Sharpening): ReLU^p re-weighting with offset, l1-normalization
   - RoPE positional embeddings (paper's configuration)
   - Stable training with p=15 (no NaN issues)

2. **Training pipeline** (`method/train.py`): GPT-2 architecture with RoPE, trained on WikiText-103

3. **Evaluation pipeline**: `method/checkpoint_eval.py` computes raw checkpoint metrics for the reproduced method and baseline; `eval/evaluate_model.py` converts raw length metrics into the method-agnostic gym scoring format.

## What Remains

- **Passkey retrieval**: Both models show 0% accuracy. The smaller gpt2-s model (45M params) trained on ~117M tokens of WikiText-103 is undertrained for this task. The paper uses 124M-param GPT-2 on FineWeb-10B (10B tokens).
- **Downstream tasks** (ARC, HellaSwag, PIQA, MMLU, SciQ, SummScreen): Not evaluated — requires lm-evaluation-harness
- **Symbolic regression** (Newton's law): Not attempted — requires PySR and custom orbital trajectory data

## Deviations from Paper

| Aspect | Paper | Reproduction |
|--------|-------|-------------|
| Dataset | FineWeb-10B (~10B tokens) | WikiText-103 (~117M tokens) |
| Model | GPT-2 124M (12 layers, 12 heads, 768 dim) | GPT-2-small 45M (6 layers, 6 heads, 384 dim) |
| Training steps | 18,865 | 10,000–14,000 |
| Absolute loss | 3.19–3.32 at 1K–8K | 4.90–5.02 at 1K–8K |

The relative pattern (LSSAR flat vs Softmax degrading) is preserved despite these deviations.

## Key Implementation Details

- LSSAR uses `_stable_relu_power` for numerically stable ReLU^p computation
- N matrix: N[i,j] = i+1 (1-indexed row position = number of tokens attended to)
- Offset matrix O: zeros in first 3 rows (1-indexed), ones elsewhere
- RoPE is applied to Q and K before l2-normalization (as per the paper)
